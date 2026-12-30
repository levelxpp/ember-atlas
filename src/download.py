"""Download the open inputs into data/. Safe to run again."""
import time, zipfile
from pathlib import Path
import requests

DATA = Path(__file__).resolve().parents[1] / "data"
URLS = {
    "mines.gpkg": "https://zenodo.org/api/records/20759680/files/surface_coal_mine_polygons.gpkg/content",
    "heat.zip": "https://zenodo.org/api/records/20960492/files/GIHS_2000_2023.zip/content",
    "plants.zip": "https://zenodo.org/api/records/24501216/files/corso_ps_database_v261.zip/content",
    "places.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_populated_places_simple.geojson",
    "countries.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson",
}

def main():
    DATA.mkdir(exist_ok=True)
    for name, url in URLS.items():
        path = DATA / name
        if path.exists():
            continue
        for _ in range(6):
            r = requests.get(url, timeout=600)
            if r.ok:
                path.write_bytes(r.content)
                break
            time.sleep(min(int(r.headers.get("Retry-After", 60)), 120))
        else:
            raise SystemExit(f"could not download {name}")
    if not (DATA / "GIHS_2000_2023").exists():
        zipfile.ZipFile(DATA / "heat.zip").extractall(DATA)
    if not (DATA / "plants.csv").exists():
        with zipfile.ZipFile(DATA / "plants.zip") as z:
            (DATA / "plants.csv").write_bytes(z.read("corso_ps_catalogue_v2.6.1.csv"))

if __name__ == "__main__":
    main()
