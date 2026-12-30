"""Does a second satellite agree? Look for burning ground at 30 m at every hot mine site, a matched cool one, and each documented fire.

Run: python src/worldcheck.py   (about ten minutes; finished sites are kept in outputs/landsat_check_scenes.csv)
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.errors import RasterioIOError
from rasterio.features import rasterize
from scipy.stats import binomtest
from shapely.geometry import Point, box, shape
import landsat as ls

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "outputs"; SCENES = OUT / "landsat_check_scenes.csv"
LEVELS = [.03, .05, .08, .10, .15]; COLS = [f"b{round(100 * x):02d}" for x in LEVELS]


def look(area, dates="2021-01-01/2023-12-31", want=4):
    """Burning pixels inside an area (lon/lat polygon) in the least cloudy scenes."""
    bb = area.bounds; items = [i for i in ls.search(bb, dates, 20) if shape(i["geometry"]).buffer(.005).contains(box(*bb))]; rows = []
    for i in sorted(items, key=lambda i: i["properties"]["eo:cloud_cover"])[:9]:
        try:                                  # a few files in the archive are damaged: go on to the next scene
            (q, t, crs), a, b = ls.read(i, "qa_pixel", bb), ls.read(i, "swir22", bb)[0], ls.read(i, "swir16", bb)[0]
        except RasterioIOError:
            continue
        inside = rasterize([gpd.GeoSeries([area], crs=4326).to_crs(crs).iloc[0]], q.shape, transform=t).astype(bool); ok = inside & ls.clear(q)
        if not inside.any() or ok.sum() < .8 * inside.sum():
            continue
        rows.append([i["id"], int(inside.sum()), int(ok.sum())] + [int((ls.burning(a, b, x) & ok).sum()) for x in LEVELS])
        if len(rows) == want:
            break
    return rows


def pairs(atlas):
    """Each site hot in 2021-23 with the cool site closest in size, in the same country where one is left."""
    hot = atlas[atlas[["heat_2021", "heat_2022", "heat_2023"]].sum(axis=1) > 0]; cool = atlas[atlas.filter(like="heat_").sum(axis=1) == 0]; used, out = set(), {}
    for i, r in hot.sort_values("area_km2", ascending=False).iterrows():
        c = cool[~cool.index.isin(used)]; same = c[c.country == r.country]; c = same if len(same) else c
        out[i] = (np.log(c.area_km2) - np.log(r.area_km2)).abs().idxmin(); used.add(out[i])
    return out


def main():
    atlas = pd.read_csv(OUT / "atlas.csv").set_index("site"); match = pairs(atlas); geo = gpd.read_file(OUT / "mine_sites.gpkg").set_index("site").geometry
    done = pd.read_csv(SCENES) if SCENES.exists() else pd.DataFrame(columns=["site", "scene", "mine_px", "clear_px", *COLS])
    todo = [i for p in match.items() for i in p if i not in set(done.site)]; area = gpd.GeoSeries(geo.loc[todo], crs=4326).to_crs(6933).buffer(250).to_crs(4326)

    def one(i):
        try:
            return [[i, *r] for r in look(area[i])]
        except Exception as e:
            print("skipped", i, repr(e)[:80]); return []
    with ThreadPoolExecutor(6) as ex:
        new = pd.DataFrame([r for rows in ex.map(one, todo) for r in rows], columns=["site", "scene", "mine_px", "clear_px", *COLS])
    d = pd.concat([done, new], ignore_index=True); d["heat_2021_23"] = d.site.isin(match); d["pair"] = d.site.map({**{a: a for a in match}, **{b: a for a, b in match.items()}}); d.to_csv(SCENES, index=False)
    s = d.groupby("site")[COLS].median().gt(0); res = {}
    p = pd.DataFrame({"hot": pd.Series({a: a for a in match}), "cool": pd.Series(match)}); p = p[p.hot.isin(s.index) & p.cool.isin(s.index)]
    for c, level in zip(COLS, LEVELS):
        a, b = s.loc[p.hot, c].to_numpy(), s.loc[p.cool, c].to_numpy(); n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
        res[str(level)] = {"hot_sites_burning": a.mean(), "cool_sites_burning": b.mean(), "only_hot": n10, "only_cool": n01, "p": binomtest(n10, n10 + n01).pvalue}
    fires = []
    for f in pd.read_csv(ROOT / "reference/documented_fires.csv").itertuples():
        circle = gpd.GeoSeries([Point(f.lon, f.lat)], crs=4326).to_crs(6933).buffer(1000 * f.radius_km).to_crs(4326).iloc[0]; r = look(circle, "2013-04-01/2026-12-30", 8)
        k = [x[3 + LEVELS.index(ls.EXCESS)] for x in r]; fires.append({"name": f.name, "scenes": len(k), "median_burning_px": float(np.median(k)) if k else None, "scenes_with_burning": sum(v > 0 for v in k)}); print(fires[-1])
    (OUT / "landsat_check.json").write_text(json.dumps({"pairs": len(p), "levels": res, "documented_fires": fires}, indent=1, default=float)); print(json.dumps({"pairs": len(p), "levels": res}, indent=1, default=float))


if __name__ == "__main__":
    main()
