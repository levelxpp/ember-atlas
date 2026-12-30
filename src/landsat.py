"""Find burning ground in 30 m Landsat 8/9 images.

Normal ground reflects less light at 2.2 um than at 1.6 um. Ground hot enough to glow (hundreds of degrees) adds its own
light, far more at 2.2 um. So a pixel whose 2.2 um value is clearly above its 1.6 um value is burning at or near the surface.
"""
import os
import threading
import time
import numpy as np
import rasterio
import requests
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

API = "https://planetarycomputer.microsoft.com/api"
EXCESS, RATIO = 0.05, 1.2
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".TIF", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")
_token, _lock = {"value": None, "at": 0.0}, threading.Lock()


def token():
    with _lock:
        if time.time() - _token["at"] > 1500:
            _token.update(value=requests.get(f"{API}/sas/v1/token/landsat-c2-l2", timeout=60).json()["token"], at=time.time())
        return _token["value"]


def search(bbox, dates, cloud=20, limit=250):
    body = {"collections": ["landsat-c2-l2"], "bbox": [float(x) for x in bbox], "datetime": dates, "limit": limit,
            "query": {"eo:cloud_cover": {"lt": cloud}, "platform": {"in": ["landsat-8", "landsat-9"]}, "landsat:collection_category": {"in": ["T1"]}}}
    for k in range(6):
        r = requests.post(f"{API}/stac/v1/search", json=body, timeout=120)
        if r.ok:
            return r.json()["features"]
        time.sleep(3 * (k + 1))
    r.raise_for_status()


def read(item, band, bbox):
    """One band over a lon/lat box, on the scene's own 30 m grid. Returns array, transform, crs."""
    for k in range(4):
        try:
            with rasterio.open(item["assets"][band]["href"] + "?" + token()) as d:
                w = from_bounds(*transform_bounds(4326, d.crs, *bbox), d.transform).round_offsets().round_lengths()
                return d.read(1, window=w, boundless=True, fill_value=1 if band == "qa_pixel" else 0), d.window_transform(w), d.crs
        except rasterio.errors.RasterioIOError as e:
            err = e; time.sleep(2 * (k + 1))
    raise err


reflectance = lambda dn: np.where(dn > 0, dn * 2.75e-5 - 0.2, np.nan)
surface_celsius = lambda dn: np.where(dn > 0, dn * 0.00341802 + 149.0 - 273.15, np.nan)
clear = lambda qa: ((qa & 0b11111) == 0) & ((qa >> 7 & 1) == 0)      # no fill, cloud, cirrus, shadow or water


def burning(swir22, swir16, excess=EXCESS):
    a, b = reflectance(swir22), reflectance(swir16)
    with np.errstate(invalid="ignore"):
        return (a - b > excess) & (a > RATIO * np.maximum(b, 0.01))
