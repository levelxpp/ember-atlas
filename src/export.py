"""Write docs/data.js, the single data file behind the dashboard."""
import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "outputs"
COLS = [f"heat_{y}" for y in range(2012, 2024)]
WINDS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]


def place_names(s):
    p = gpd.read_file(ROOT / "data/places.geojson")[["name", "latitude", "longitude"]]
    a, b = np.radians(s[["lat", "lon"]].to_numpy()), np.radians(p[["latitude", "longitude"]].to_numpy())
    d, i = BallTree(b, metric="haversine").query(a); km = d[:, 0] * 6371; b = b[i[:, 0]]
    dlon = a[:, 1] - b[:, 1]
    bearing = np.degrees(np.arctan2(np.sin(dlon) * np.cos(a[:, 0]), np.cos(b[:, 0]) * np.sin(a[:, 0]) - np.sin(b[:, 0]) * np.cos(a[:, 0]) * np.cos(dlon))) % 360
    return [f"{k:.0f} km {WINDS[int((w + 22.5) // 45) % 8]} of {n}" if k >= 1 else n for k, w, n in zip(km, bearing, p.name.iloc[i[:, 0]])]


def main():
    s = pd.read_csv(OUT / "mine_sites.csv"); p = pd.read_csv(OUT / "scores.csv")[["site", "p_hot_2021_23"]]; t = pd.read_csv(OUT / "trends.csv")[["site", "slope_per_year", "q"]]
    s = s.merge(p, on="site").merge(t, on="site", how="left"); s["place"] = place_names(s)
    s.loc[(s.country == "India") & s.lat.between(23.62, 23.85) & s.lon.between(86.12, 86.50) & (s.area_km2 > 50), "place"] = "Jharia coalfield"
    sites = [[int(r.site), r.place, r.country, round(r.lat, 3), round(r.lon, 3), round(r.area_km2, 2), [int(getattr(r, c)) for c in COLS], round(r.p_hot_2021_23, 3),
              None if pd.isna(r.q) else round(r.slope_per_year, 1), None if pd.isna(r.q) else round(r.q, 3)] for r in s.itertuples()]
    land = gpd.read_file(ROOT / "data/countries.geojson"); land = land[land.ADMIN != "Antarctica"].dissolve().simplify(.18).explode()
    rings = [[[round(x, 1), round(y, 1)] for x, y in g.exterior.coords] for g in land.to_crs(land.crs) if g.area > .15]
    data = {"sites": sites, "land": rings, "fires": json.loads(pd.read_csv(ROOT / "reference/documented_fires.csv").merge(pd.read_csv(OUT / "documented_fire_check.csv")[["name", "found", "nearest_km"]], on="name").to_json(orient="records")),
            "model": json.loads((OUT / "model_results.json").read_text()), "check": json.loads((OUT / "validation.json").read_text()), "landsat": json.loads((OUT / "landsat_check.json").read_text())}
    (ROOT / "docs").mkdir(exist_ok=True); (ROOT / "docs/data.js").write_text("window.ATLAS = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c") + ";\n", encoding="utf-8")
    s[["site", "place", "country", "lat", "lon", "area_km2", "p_hot_2021_23", "slope_per_year", "q", *COLS]].to_csv(OUT / "atlas.csv", index=False)
    print(len(sites), "sites,", len(rings), "land rings")


if __name__ == "__main__":
    main()
