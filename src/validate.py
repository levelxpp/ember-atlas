"""Does the atlas light up where coal fires are documented? And which mines are getting hotter?"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, kendalltau, theilslopes

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "outputs"
YEARS = list(range(2012, 2024)); COLS = [f"heat_{y}" for y in YEARS]


def km(lat, lon, lats, lons):
    a, b = np.radians(lat), np.radians(lats)
    x = np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(np.asarray(lons) - lon) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(x))


def main():
    src = pd.read_csv(OUT / "heat_sources.csv"); s = pd.read_csv(OUT / "mine_sites.csv"); fires = pd.read_csv(ROOT / "reference/documented_fires.csv")
    src = src[~src.plant_heat & (src[COLS].sum(axis=1) > 0)]
    rows = []
    for f in fires.itertuples():
        d = km(f.lat, f.lon, src.lat, src.lon); hit = d <= f.radius_km
        # chance level: how often a coal mine in the same country has heat within the same distance
        base = np.mean([(km(m.lat, m.lon, src.lat, src.lon) <= f.radius_km).any() for m in s[s.country == f.country].itertuples()])
        rows.append({"name": f.name, "country": f.country, "kind": f.kind, "radius_km": f.radius_km, "found": bool(hit.any()), "nearest_km": round(float(d.min()), 1),
                     "detections_2012_23": int(src[COLS][hit].to_numpy().sum()), "chance": round(float(base), 3)})
    v = pd.DataFrame(rows); v.to_csv(OUT / "documented_fire_check.csv", index=False); print(v.to_string(index=False))
    rng = np.random.default_rng(0); sim = (rng.random((200_000, len(v))) < v.chance.to_numpy()).sum(1)
    res = {"fires": len(v), "found": int(v.found.sum()), "expected_by_chance": float(v.chance.sum()), "p_value": float((sim >= v.found.sum()).mean())}

    hot = s[(s[COLS] > 0).sum(axis=1) >= 6].copy(); h = hot[COLS].to_numpy(float)
    hot["tau"], hot["p"] = zip(*[kendalltau(YEARS, r) for r in h]); hot["slope_per_year"] = [theilslopes(r, YEARS)[0] for r in h]; hot["q"] = false_discovery_control(hot.p)
    hot["mean_2012_14"], hot["mean_2021_23"] = h[:, :3].mean(1).round(1), h[:, -3:].mean(1).round(1)
    hot[["site", "country", "lat", "lon", "area_km2", "mean_2012_14", "mean_2021_23", "slope_per_year", "tau", "p", "q"]].sort_values("slope_per_year", ascending=False).round(4).to_csv(OUT / "trends.csv", index=False)
    up, down = hot[(hot.q < .1) & (hot.tau > 0)], hot[(hot.q < .1) & (hot.tau < 0)]
    res["trends"] = {"tested": len(hot), "rising": len(up), "falling": len(down), "rising_by_country": up.country.value_counts().to_dict(), "falling_by_country": down.country.value_counts().to_dict()}
    mine = src[src.at_mine]; j = mine.lat.between(23.62, 23.85) & mine.lon.between(86.12, 86.50)
    groups = {"Jharia": j, "Other Indian mines": ~j & (mine.nation == "India"), "Chinese mines": mine.nation == "China", "South African mines": mine.nation == "South Africa", "All other mines": ~j}
    res["groups"] = {}
    for n, k in groups.items():
        y = mine[k][COLS].sum().to_numpy(); t = kendalltau(YEARS, y); res["groups"][n] = {"change_pct": 100 * (y[-3:].mean() / y[:3].mean() - 1), "tau": t[0], "p": t[1], "yearly": y.tolist()}
    (OUT / "validation.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: x for k, x in res.items() if k != "groups"}, indent=1)); print({k: (round(x["change_pct"], 1), round(x["p"], 4)) for k, x in res["groups"].items()})


if __name__ == "__main__":
    main()
