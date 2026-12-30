import json
import sys
from pathlib import Path
from types import SimpleNamespace as N
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import assistant  # noqa: E402
import landsat  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
import api  # noqa: E402

web = TestClient(api.app); con = assistant.connect(); atlas = pd.read_csv(ROOT / "outputs/atlas.csv"); src = pd.read_csv(ROOT / "outputs/heat_sources.csv")


def test_sites_are_unique_and_on_earth():
    assert atlas.site.is_unique and atlas.lat.between(-90, 90).all() and atlas.lon.between(-180, 180).all()
    assert atlas.p_hot_2021_23.between(0, 1).all()


def test_plant_heat_never_reaches_a_site():
    link = pd.read_csv(ROOT / "outputs/site_heat_links.csv")
    clean = link[~link.plant_heat].merge(src, on="heat_id").groupby("site").heat_2023.sum()
    assert (atlas.set_index("site").heat_2023.sub(clean, fill_value=0) == 0).all()


def test_model_beats_every_rule():
    m = json.loads((ROOT / "outputs/model_results.json").read_text())["models"]; x = m.pop("XGBoost, unseen countries")
    assert all(x["ap"] > r["ap"] and r["xgb_gain_ci"][0] > 0 for r in m.values())


@pytest.mark.parametrize("sql", ["DROP TABLE atlas", "SELECT 1; SELECT 2", "SELECT * FROM read_csv('/etc/passwd')", "COPY atlas TO 'x.csv'", "SELECT * FROM '/etc/passwd'", "UPDATE atlas SET q = 0"])
def test_unsafe_sql_is_refused(sql):
    with pytest.raises(Exception):
        assistant.run_sql(con, sql)


@pytest.mark.parametrize("case", json.loads((ROOT / "evals/questions.json").read_text()), ids=lambda c: c["q"][:40])
def test_reference_answers_run(case):
    assert assistant.run_sql(con, case["sql"])


class FakeClaude:
    """Plays a model that first writes broken SQL, then corrects itself."""
    def __init__(self):
        self.messages = self; self.turn = 0; self.seen = []

    def create(self, messages, **_):
        self.seen.append(messages[-1]); self.turn += 1
        if self.turn < 3:
            sql = "SELECT nope FROM atlas" if self.turn == 1 else "SELECT COUNT(*) AS n FROM atlas"
            return N(content=[N(type="tool_use", id=str(self.turn), input={"sql": sql})])
        return N(content=[N(type="text", text="There are " + str(json.loads(self.seen[-1]["content"][0]["content"])[0]["n"]) + " sites.")])


def test_assistant_recovers_from_a_bad_query():
    fake = FakeClaude(); r = assistant.ask("How many sites?", fake, con)
    assert r["answer"] == f"There are {len(atlas)} sites." and fake.seen[1]["content"][0]["is_error"] and len(r["sql"]) == 2


def test_api():
    top = web.get("/api/sites", params={"country": "india", "limit": 3}).json(); assert top[0]["place"] == "Jharia coalfield" and len(top) == 3
    one = web.get(f"/api/sites/{top[0]['site']}").json(); assert one["heat"]["2023"] == top[0]["heat_2023"]
    assert web.get("/api/sites/999999").status_code == 404 and web.get("/api/sites", params={"limit": 0}).status_code == 422
    assert sum(c["sites"] for c in web.get("/api/countries").json()) == len(atlas)


def test_ask_needs_a_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False); assert web.post("/api/ask", json={"question": "How many sites?"}).status_code == 503


def dn(reflectance):
    return np.array([round((x + 0.2) / 2.75e-5) for x in reflectance])


def test_burning_needs_more_light_at_the_longer_wavelength():
    #        glowing ground, bare soil, vegetation, dark water, barely above the limit's ratio
    swir22 = dn([0.60, 0.25, 0.08, 0.005, 0.52]); swir16 = dn([0.35, 0.30, 0.20, 0.002, 0.46])
    assert landsat.burning(swir22, swir16).tolist() == [True, False, False, False, False]
    assert not landsat.burning(np.array([0]), np.array([0])).any()      # no data is never fire


def test_cloud_shadow_and_water_are_masked():
    assert landsat.clear(np.array([1 << 6, 1 << 3, 1 << 4, 1 << 7, 1])).tolist() == [True, False, False, False, False]


def test_jharia_results_hold_together():
    j = json.loads((ROOT / "outputs/jharia.json").read_text()); looks = pd.read_csv(ROOT / "outputs/jharia_scenes.csv"); w = pd.read_csv(ROOT / "outputs/jharia_winters.csv").set_index("winter")
    assert len(looks) == j["scenes"] and (looks.groupby("winter").burning_ha.median() - w.burning_ha).abs().max() < .06
    m = j["forecast"]["mean"]; assert m["Both models"]["caught_2pct"] > m["Rule: nearest burning ground"]["caught_2pct"] and m["gain_2pct_ci"][0] > 0


def test_landsat_check_matches_its_scene_table():
    d = pd.read_csv(ROOT / "outputs/landsat_check_scenes.csv"); r = json.loads((ROOT / "outputs/landsat_check.json").read_text())
    s = d.groupby(["pair", "heat_2021_23"]).b05.median().gt(0).unstack().dropna()
    assert len(s) == r["pairs"] and abs(s[True].mean() - r["levels"]["0.05"]["hot_sites_burning"]) < 1e-9 and abs(s[False].mean() - r["levels"]["0.05"]["cool_sites_burning"]) < 1e-9


def test_saved_forecasts_are_judged_only_after_their_winter(tmp_path, monkeypatch):
    pytest.importorskip("torch"); jharia = pytest.importorskip("jharia"); monkeypatch.setattr(jharia, "LOG", tmp_path)
    zones = {"Both models": np.array([1, 2]), "Rule: nearest burning ground": np.array([1, 5])}; jharia.freeze(zones, 2020, "test")
    before = {"burn": np.array([[True, False, False], [False, False, False]]), "freq": np.array([[1, 0, 0], [0, 0, 0]])}
    after = {"burn": np.array([[True, True, True], [False, True, False]]), "freq": np.ones((2, 3))}; aoi = np.ones((2, 3), bool)
    monkeypatch.setattr(jharia, "over", lambda w: False); assert jharia.judge({2020: before, 2021: after}, aoi)[0]["status"] == "waiting"
    monkeypatch.setattr(jharia, "over", lambda w: True); got = jharia.judge({2020: before, 2021: after}, aoi)[0]
    assert got["new_burning_pixels"] == 3 and got["caught"] == {"Both models": 2 / 3, "Rule: nearest burning ground": 1 / 3}
