"""Join coal mines to satellite heat and write one row per mine site."""
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
YEARS = list(range(2012, 2024))   # VIIRS has flown since late 2011; earlier *_V columns are not observations
EQUAL_AREA = 6933
TOUCH_M = 250                     # heat source counts as "at the mine" within this distance
JOIN_M = 1000                     # polygons closer than this are one mine site
PLANT_M = 1000                    # a power, steel or cement plant this close to the heat footprint explains the heat


def load():
    heat = gpd.read_file(DATA / "GIHS_2000_2023" / "GIHS_2000_2023.shp").to_crs(EQUAL_AREA)
    mines = gpd.read_file(DATA / "mines.gpkg").to_crs(EQUAL_AREA)
    mines["geometry"] = mines.make_valid()
    world = gpd.read_file(DATA / "countries.geojson")[["ADMIN", "geometry"]].to_crs(EQUAL_AREA)
    p = pd.read_csv(DATA / "plants.csv", sep=";", encoding="latin1", low_memory=False)
    plants = gpd.GeoDataFrame(p[["plant_name", "sector"]], geometry=gpd.points_from_xy(p.longitude, p.latitude), crs=4326).to_crs(EQUAL_AREA)
    return heat, mines, world, plants


def build():
    heat, mines, world, plants = load()
    near_plant = gpd.sjoin_nearest(heat[["geometry"]], plants, distance_col="m")
    near_plant = near_plant[~near_plant.index.duplicated()].reindex(heat.index)
    by_plant = (near_plant.m <= PLANT_M).to_numpy()
    near = gpd.GeoDataFrame(geometry=mines.buffer(JOIN_M / 2))
    pairs = gpd.sjoin(near, near, predicate="intersects")
    graph = coo_matrix((np.ones(len(pairs)), (pairs.index, pairs.index_right)), shape=(len(mines),) * 2)
    mines["site"] = connected_components(graph, directed=False)[1]

    sites = mines.dissolve("site")[["geometry"]]
    sites["area_km2"] = mines.assign(a=mines.area / 1e6).groupby("site").a.sum()
    sites["n_poly"] = mines.groupby("site").size()
    sites["perim_km"] = sites.length / 1e3
    pts = gpd.GeoDataFrame(geometry=sites.representative_point(), index=sites.index, crs=EQUAL_AREA)
    country = gpd.sjoin_nearest(pts, world)
    sites["country"] = country[~country.index.duplicated()].ADMIN
    lonlat = pts.to_crs(4326).geometry
    sites["lon"], sites["lat"] = lonlat.x, lonlat.y

    link = gpd.sjoin(gpd.GeoDataFrame(geometry=sites.buffer(TOUCH_M), crs=EQUAL_AREA), heat[["geometry"]], predicate="intersects")
    link = link[["index_right"]].rename(columns={"index_right": "heat_id"}).rename_axis("site").reset_index()
    v = heat[[f"{y}_V" for y in YEARS]].to_numpy(float)
    h = np.zeros((len(sites), len(YEARS)))
    for i, k in zip(sites.index.get_indexer(link.site), link.heat_id):
        if not by_plant[k]:                # keep only heat that no known plant explains
            h[i] += v[k]
    sites[[f"heat_{y}" for y in YEARS]] = h

    centre = heat.representative_point().to_crs(4326)
    sources = pd.DataFrame(v, columns=[f"heat_{y}" for y in YEARS]).rename_axis("heat_id")
    sources.insert(0, "lon", centre.x.to_numpy()); sources.insert(1, "lat", centre.y.to_numpy())
    sources.insert(2, "nation", heat.Nation.to_numpy()); sources.insert(3, "at_mine", np.isin(np.arange(len(heat)), link.heat_id))
    sources.insert(4, "km_to_plant", (near_plant.m.to_numpy() / 1000).round(2)); sources.insert(5, "plant", near_plant.plant_name.to_numpy())
    sources.insert(6, "plant_heat", by_plant)
    link["plant_heat"] = by_plant[link.heat_id]
    return sites, link, sources


def main():
    OUT.mkdir(exist_ok=True)
    sites, link, sources = build()
    sites.drop(columns="geometry").to_csv(OUT / "mine_sites.csv")
    sites.reset_index()[["site", "geometry"]].to_crs(4326).to_file(OUT / "mine_sites.gpkg", driver="GPKG")
    link.to_csv(OUT / "site_heat_links.csv", index=False)
    sources.to_csv(OUT / "heat_sources.csv")
    print(len(sites), "mine sites;", (sites.filter(like="heat_").sum(axis=1) > 0).sum(), "ever hot;", link.heat_id.nunique(), "heat sources at mines, of which", link[link.plant_heat].heat_id.nunique(), "beside a plant")


if __name__ == "__main__":
    main()
