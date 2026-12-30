"""Jharia at 30 m: how much ground burns each winter, and where will it burn next?

Winter means November to February, when the sky is clear and the ground is cool. Run: python src/jharia.py
  --check    only say whether new images have arrived since the last run (used by the monthly update)
  --freeze   also save today's warning zone in forecasts/, so that it can be judged when the winter is over
"""
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
import rasterio
from scipy import ndimage as ndi
from scipy.stats import kendalltau, theilslopes
from shapely.geometry import box, shape
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier
import landsat as ls

ROOT = Path(__file__).resolve().parents[1]; OUT, CACHE = ROOT / "outputs", ROOT / "data/landsat"; LOG = ROOT / "forecasts"
BBOX, EPSG = (86.10, 23.62, 86.50, 23.86), 32645
BANDS = ["lwir11", "swir22", "swir16", "nir08", "red", "green", "blue", "qa_pixel"]
TRAIN, CHECK = range(2014, 2021), 2021      # winter a forecast is made in; it predicts the next one. Later winters are for testing.
NOW = dt.date.today(); NEWEST = NOW.year if NOW.month >= 11 else NOW.year - 1
over = lambda w: NOW >= dt.date(w + 1, 3, 15)      # the winter has ended and its images have had two weeks to arrive
name = lambda w: f"{w}-{(w + 1) % 100:02d}"
x0, y0, x1, y1 = transform_bounds(4326, EPSG, *BBOX)
LEFT, BOTTOM = np.floor(x0 / 30) * 30 - 15, np.floor(y0 / 30) * 30 - 15
WIDTH, HEIGHT = int((x1 - LEFT) // 30), int((y1 - BOTTOM) // 30); TOP = BOTTOM + 30 * HEIGHT; GRID = from_origin(LEFT, TOP, 30, 30)


def find(first=2013):
    items = []
    for y in range(first, NEWEST + 1):
        items += [i for i in ls.search(BBOX, f"{y}-11-01/{y + 1}-02-28", 15) if shape(i["geometry"]).buffer(.01).contains(box(*BBOX))]
    return items


def download():
    CACHE.mkdir(parents=True, exist_ok=True)

    def one(i):
        path = CACHE / f"jh_{i['id']}.npz"
        if not path.exists():
            a = {}
            for b in BANDS:
                with rasterio.open(i["assets"][b]["href"] + "?" + ls.token()) as d:
                    a[b] = d.read(1, window=from_bounds(LEFT, BOTTOM, LEFT + 30 * WIDTH, TOP, d.transform), out_shape=(HEIGHT, WIDTH), boundless=True, fill_value=1 if b == "qa_pixel" else 0)
            np.savez_compressed(path, **a)
        t = pd.Timestamp(i["properties"]["datetime"])
        return {"id": i["id"], "date": t.strftime("%Y-%m-%d"), "winter": t.year if t.month >= 11 else t.year - 1, "satellite": i["id"][:4]}

    with ThreadPoolExecutor(8) as ex:
        return pd.DataFrame(ex.map(one, find())).drop_duplicates("id").sort_values("date").reset_index(drop=True)


def area_of_interest():
    """Within 500 m of a mine outline and at least 1.5 km from a power, steel or cement plant."""
    here = box(LEFT - 2000, BOTTOM - 2000, LEFT + 30 * WIDTH + 2000, TOP + 2000)
    mines = gpd.read_file(ROOT / "data/mines.gpkg").to_crs(EPSG); mines = mines[mines.intersects(here)]
    p = pd.read_csv(ROOT / "data/plants.csv", sep=";", encoding="latin1", low_memory=False)
    p = gpd.GeoSeries(gpd.points_from_xy(p.longitude, p.latitude), crs=4326); p = p[p.x.between(85.9, 86.7) & p.y.between(23.4, 24.1)].to_crs(EPSG)
    draw = lambda g: rasterize(g, (HEIGHT, WIDTH), transform=GRID).astype(bool)
    return draw(mines.buffer(500)) & ~draw(p.buffer(1500))


def winters(scenes, aoi):
    """Per scene: burning hectares. Per winter: median layers and the ground that burned repeatedly."""
    rows, layers = [], {}
    for w, group in scenes.groupby("winter"):
        stack, burn, seen = {k: [] for k in ("excess", "heat", "ndvi", "swir16", "red")}, 0, 0
        for s in group.itertuples():
            a = np.load(CACHE / f"jh_{s.id}.npz"); ok = ls.clear(a["qa_pixel"])
            if ok.mean() < .9:
                continue
            b = ls.burning(a["swir22"], a["swir16"]) & ok; hot = ls.burning(a["swir22"], a["swir16"], .15) & ok
            r22, r16, nir, red = (ls.reflectance(a[k]) for k in ("swir22", "swir16", "nir08", "red")); t = ls.surface_celsius(a["lwir11"]); t = t - np.nanmedian(t[ok])
            rows.append({"date": s.date, "winter": w, "satellite": s.satellite, "burning_ha": .09 * (b & aoi).sum(), "very_hot_ha": .09 * (hot & aoi).sum(), "degrees_above_surroundings": float(np.nanmedian(t[b & aoi]))})
            for k, v in dict(excess=r22 - r16, heat=t, ndvi=(nir - red) / (nir + red + 1e-6), swir16=r16, red=red).items():
                v = v.astype("f4"); v[~ok] = np.nan; stack[k].append(v)
            burn, seen = burn + b, seen + ok
        if len(stack["red"]) < 3:             # too few clear looks to judge this winter yet
            rows = [q for q in rows if q["winter"] != w]; continue
        with np.errstate(all="ignore"):
            d = {k: np.nanmedian(np.stack(v), 0) for k, v in stack.items()}
        d = {k: np.nan_to_num(v, nan=np.nanmedian(v)) for k, v in d.items()}
        d["freq"] = (burn / np.maximum(seen, 1)).astype("f4"); d["burn"] = (burn >= 2) & (d["freq"] >= .3); layers[w] = d
    return pd.DataFrame(rows), layers


def features(now, before):
    near = lambda b, n: ndi.uniform_filter(b.astype("f4"), n) * n * n
    f = {"dist": ndi.distance_transform_edt(~now["burn"]) * 30, "n90": near(now["burn"], 7), "n300": near(now["burn"], 21), "freq": now["freq"], "freq_prev": before["freq"], "dist_prev": ndi.distance_transform_edt(~before["burn"]) * 30}
    for k in ("excess", "heat", "ndvi", "swir16", "red"):
        f[k], f[k + "_near"], f[k + "_change"] = now[k], ndi.uniform_filter(now[k], 5), now[k] - before[k]
    f["excess_max"], f["heat_max"] = ndi.maximum_filter(now["excess"], 5), ndi.maximum_filter(now["heat"], 9)
    return f


block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())


class UNet(nn.Module):
    def __init__(self, c=12, w=16):
        super().__init__(); self.a, self.b, self.c, self.d, self.e = block(c, w), block(w, 2 * w), block(2 * w, 4 * w), block(6 * w, 2 * w), block(3 * w, w)
        self.out = nn.Conv2d(w, 1, 1); nn.init.constant_(self.out.bias, -6.0)      # new burning ground is rare

    def forward(self, x):
        a = self.a(x); b = self.b(F.max_pool2d(a, 2)); c = self.c(F.max_pool2d(b, 2)); up = lambda v, like: F.interpolate(v, size=like.shape[-2:])
        return self.out(self.e(torch.cat([up(self.d(torch.cat([up(c, b), b], 1)), a), a], 1)))[:, 0]


def forecast(layers, aoi):
    """Of ground that did not burn at all this winter, which will burn next winter?"""
    f = {w: features(layers[w], layers[w - 1]) for w in layers if w - 1 in layers}; tests = [w for w in f if w > CHECK and w + 1 in layers]; names = list(f[2014])
    ask = {w: aoi & ~layers[w]["burn"] & (layers[w]["freq"] == 0) for w in f}; truth = {w: layers[w + 1]["burn"] for w in f if w + 1 in layers}
    table = lambda w: np.stack([f[w][n][ask[w]] for n in names], 1)
    rng = np.random.default_rng(0); xs, ys = [], []
    for w in TRAIN:
        t = truth[w][ask[w]]; keep = t | (rng.random(len(t)) < .1); xs.append(table(w)[keep]); ys.append(t[keep])
    x, y = np.concatenate(xs), np.concatenate(ys)
    trees = [XGBClassifier(n_estimators=400, max_depth=5, learning_rate=.05, subsample=.8, colsample_bytree=.7, min_child_weight=5, reg_lambda=3, random_state=s, n_jobs=2).fit(x, y) for s in range(3)]

    ch = ["excess", "heat", "ndvi", "swir16", "red", "freq", "freq_prev", "excess_change", "heat_change", "ndvi_change"]
    mu, sd = ({n: np.mean([g(f[w][n][aoi]) for w in TRAIN]) for n in ch} for g in (np.mean, np.std))
    image = lambda w: torch.tensor(np.stack([np.clip((f[w][n] - mu[n]) / (sd[n] + 1e-6), -8, 8) for n in ch] + [np.exp(-f[w]["dist"] / 300), np.exp(-f[w]["dist"] / 1500)]).astype("f4"))
    img = {w: image(w) for w in f}; tt, vv = ({w: torch.tensor(m[w].astype("f4")) for w in truth} for m in (truth, ask)); where = {w: np.argwhere(truth[w] & ask[w]) for w in TRAIN}

    def run(net, w):
        net.eval()
        with torch.no_grad():
            return net(img[w][None])[0].numpy()

    nets, S = [], 96
    for seed in range(2):
        torch.manual_seed(seed); r = np.random.default_rng(seed); net = UNet(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); best = (-1, None)
        for step in range(1, 901):
            net.train(); batch = []
            for _ in range(12):
                w = TRAIN[r.integers(len(TRAIN))]; c = where[w][r.integers(len(where[w]))] + r.integers(-40, 41, 2)
                i, j = int(np.clip(c[0] - 48, 0, HEIGHT - S)), int(np.clip(c[1] - 48, 0, WIDTH - S)); p = torch.cat([img[w][:, i:i + S, j:j + S], tt[w][None, i:i + S, j:j + S], vv[w][None, i:i + S, j:j + S]])
                batch.append(torch.rot90(p.flip(2) if r.random() < .5 else p, int(r.integers(4)), (1, 2)))
            b = torch.stack(batch); loss = (F.binary_cross_entropy_with_logits(net(b[:, :-2]), b[:, -2], reduction="none") * b[:, -1]).sum() / b[:, -1].sum()
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 100 == 0:                                    # choose the stopping point on the 2021 winter only
                q = average_precision_score(truth[CHECK][ask[CHECK]], run(net, CHECK)[ask[CHECK]])
                if q > best[0]:
                    best = (q, {k: v.clone() for k, v in net.state_dict().items()})
        net.load_state_dict(best[1]); nets.append(net)

    rank = lambda v: v.argsort().argsort() / len(v)
    def score(w):
        a = ask[w]; t = np.mean([m.predict_proba(table(w))[:, 1] for m in trees], 0); u = np.mean([run(n, w) for n in nets], 0)[a]
        return {"Both models": rank(t) + rank(u), "XGBoost": t, "U-Net": u, "Rule: nearest burning ground": -f[w]["dist"][a], "Rule: hottest surface": f[w]["heat"][a]}
    cells = (np.arange(HEIGHT)[:, None] // 50) * 1000 + np.arange(WIDTH)[None] // 50; res = {}; parts = []
    caught = lambda t, s, share: t[np.argsort(-s)[:int(share * len(s))]].sum() / t.sum()
    for w in tests:
        t = truth[w][ask[w]]; s = score(w); parts.append((t, s, cells[ask[w]]))
        for k, v in s.items():
            res.setdefault(k, []).append({"winter": w + 1, "ap": average_precision_score(t, v), "auc": roc_auc_score(t, v), **{f"caught_{int(100 * q)}pct": caught(t, v, q) for q in (.01, .02, .05)}})
    summary = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0] if m != "winter"} for k, v in res.items()}
    # resample 1.5 km blocks for the gain over the distance rule in the share caught by a warning zone of 2% of the area
    rng = np.random.default_rng(1); gain = []; pre = []
    for t, s, c in parts:
        top = {k: np.isin(np.arange(len(t)), np.argsort(-s[k])[:int(.02 * len(t))]) for k in ("Both models", "Rule: nearest burning ground")}
        g = pd.DataFrame({"c": c, "t": t, **{k: v & t for k, v in top.items()}}).groupby("c").sum(); pre.append(g[g.t > 0])
    for _ in range(2000):
        gain.append(np.mean([(lambda q: (q["Both models"].sum() - q["Rule: nearest burning ground"].sum()) / q.t.sum())(g.iloc[rng.integers(len(g), size=len(g))]) for g in pre]))
    summary["gain_2pct_ci"] = [float(v) for v in np.percentile(gain, [2.5, 97.5])]
    last = max(f); s = score(last); flat = np.flatnonzero(ask[last]); size = int(.02 * len(flat))
    zones = {k: np.sort(flat[np.argsort(-s[k])[:size]]) for k in ("Both models", "Rule: nearest burning ground")}
    return {"by_winter": res, "mean": summary, "new_pixels": {int(w) + 1: int(truth[w][ask[w]].sum()) for w in tests}, "zone_km2": size * .0009, "made_in": int(last), "for_winter": int(last) + 1}, zones


def freeze(zones, last, note):
    """Save a warning zone with its date. A saved forecast is never changed afterwards."""
    LOG.mkdir(exist_ok=True); path = LOG / f"winter_{name(last + 1)}_made_{NOW}.json"
    if not path.exists():
        path.write_text(json.dumps({"made_on": str(NOW), "for_winter": int(last) + 1, "made_in_winter": int(last), "note": note, "grid": {"epsg": EPSG, "left": LEFT, "top": TOP, "pixel_m": 30, "width": WIDTH, "height": HEIGHT},
                                    "pixels": {k: [int(v) for v in z] for k, z in zones.items()}}, separators=(",", ":")) + "\n"); print("saved", path.name)


def judge(layers, aoi):
    """Score every saved forecast whose winter is over: how much of the ground that started burning lay inside its zone?"""
    out = []
    for path in sorted(LOG.glob("winter_*.json")):
        d = json.loads(path.read_text()); w = d["for_winter"]; row = {"file": path.name, "made_on": d["made_on"], "for_winter": w, "status": "waiting"}
        if w in layers and w - 1 in layers and over(w):
            new = np.flatnonzero(layers[w]["burn"] & aoi & ~layers[w - 1]["burn"] & (layers[w - 1]["freq"] == 0))
            row |= {"status": "judged", "new_burning_pixels": len(new), "caught": {k: float(np.isin(new, z).mean()) for k, z in d["pixels"].items()}}
        out.append(row)
    return out


def photo(scenes):
    """True-colour picture for the map: the middle value of one winter's scenes, which removes haze."""
    from PIL import Image
    rgb = [np.nanmedian([ls.reflectance(np.load(CACHE / f"jh_{i}.npz")[k]) for i in scenes.id], 0) for k in ("red", "green", "blue")]
    rgb = np.stack([(b - np.nanpercentile(b, .5)) / (np.nanpercentile(b, 99.5) - np.nanpercentile(b, .5)) for b in rgb], 2)
    Image.fromarray((np.clip(rgb, 0, 1) ** .9 * 255).astype("u1")).save(ROOT / "docs/jharia.jpg", quality=84)


def pictures(scenes, layers, aoi, zone):
    """Files for the dashboard: one satellite photo, one burning layer per winter, and the warning zone."""
    last = max(layers); full = last if over(last) else last - 1; photo(scenes[scenes.winter == full])
    spots = {str(w): [int(v) for v in np.flatnonzero(d["burn"] & aoi)] for w, d in layers.items()}
    towns = gpd.GeoSeries(gpd.points_from_xy([86.4304, 86.4203, 86.3300], [23.7957, 23.7516, 23.8000]), crs=4326).to_crs(EPSG)
    places = [[n, round((q.x - LEFT) / 30), round((TOP - q.y) / 30)] for n, q in zip(["Dhanbad", "Jharia", "Katras"], towns)]
    return {"places": places, "width": WIDTH, "height": HEIGHT, "photo_winter": int(full), "winter_over": over(last), "last_image": scenes[scenes.winter == last].date.max(), "burning": spots, "zone": [int(v) for v in zone]}


def main():
    seen = OUT / "jharia_images.csv"
    if "--check" in sys.argv:
        old = pd.read_csv(seen); d = json.loads((OUT / "jharia.json").read_text()); fresh = {i["id"] for i in find(NEWEST)} - set(old.id)
        print("new=" + str(bool(fresh) or over(d["last_winter"]) != d["winter_over"]).lower()); return
    scenes, aoi = download(), area_of_interest(); looks, layers = winters(scenes, aoi); scenes[["id", "date"]].to_csv(seen, index=False); last = max(layers)
    looks.round(2).to_csv(OUT / "jharia_scenes.csv", index=False)
    y = looks.groupby("winter").agg(scenes=("date", "size"), burning_ha=("burning_ha", "median"), lowest=("burning_ha", "min"), highest=("burning_ha", "max"), very_hot_ha=("very_hot_ha", "median"), degrees_above=("degrees_above_surroundings", "median"))
    y["landsat8_only_ha"] = looks[looks.satellite == "LC08"].groupby("winter").burning_ha.median(); y.round(1).to_csv(OUT / "jharia_winters.csv"); print(y.round(1).to_string())
    trend = {}
    for c in ("burning_ha", "landsat8_only_ha", "very_hot_ha"):
        k = kendalltau(y.index, y[c]); s = theilslopes(y[c], y.index); a, b = y[c].loc[2013:2016].mean(), y[c].iloc[-4:].mean()
        trend[c] = {"tau": k[0], "p": k[1], "ha_per_year": s[0], "ha_per_year_ci": [s[2], s[3]], "mean_first_4": a, "mean_last_4": b, "change_pct": 100 * (b / a - 1)}
    result, zones = forecast(layers, aoi); zone = zones["Both models"]
    if "--freeze" in sys.argv:
        freeze(zones, last, "made before the winter was over" if not over(last) else "made after the winter was over")
    elif over(last) and not any(json.loads(p.read_text())["note"] == "made after the winter was over" for p in LOG.glob(f"winter_{name(last + 1)}_*.json")):
        freeze(zones, last, "made after the winter was over")
    result["saved_forecasts"] = judge(layers, aoi)
    (OUT / "jharia.json").write_text(json.dumps({"scenes": len(looks), "last_winter": int(last), "winter_over": over(last), "area_km2": float(aoi.sum() * .0009), "trend": trend, "forecast": result}, indent=1, default=float))
    (ROOT / "docs/jharia.js").write_text("window.JHARIA = " + json.dumps({**pictures(scenes, layers, aoi, zone), "winters": y.round(1).reset_index().to_dict("records"), "trend": trend, "forecast": result}, separators=(",", ":"), default=float).replace("NaN", "null") + ";\n")
    print(json.dumps({"trend": trend, "mean": result["mean"], "new": result["new_pixels"], "zone_km2": result["zone_km2"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
