"""swissALTI3D terrain model (2 m) via the swisstopo STAC API.

Note: swissALTI3D represents the terrain at its acquisition (2019 onward), i.e.
present-day ice surfaces. Used as a model input for historical epochs it
carries information about today's glacier extent; see README.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import reproject

from .config import CRS, RAW
from .imagery import BBox

STAC_ITEMS = "https://data.geo.admin.ch/api/stac/v1/collections/ch.swisstopo.swissalti3d/items"
DEM_DIR = RAW / "swissalti3d"
_to_wgs = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
_session = requests.Session()


def _items(bbox: BBox) -> dict[str, str]:
    """Latest 2 m GeoTIFF href per 1 km tile intersecting bbox."""
    lon0, lat0 = _to_wgs.transform(bbox.xmin, bbox.ymin)
    lon1, lat1 = _to_wgs.transform(bbox.xmax, bbox.ymax)
    url = STAC_ITEMS
    params = {"bbox": f"{lon0},{lat0},{lon1},{lat1}", "limit": 100}
    best: dict[str, tuple[str, str]] = {}
    while url:
        r = _session.get(url, params=params, timeout=60)
        r.raise_for_status()
        d = r.json()
        for f in d["features"]:
            tile = f["id"].rsplit("_", 1)[-1]  # e.g. 2671-1161
            dt = f["properties"]["datetime"]
            href = next(
                (a["href"] for k, a in f["assets"].items() if k.endswith(".tif") and "_2_2056" in k),
                None,
            )
            if href and (tile not in best or dt > best[tile][0]):
                best[tile] = (dt, href)
        url = next((l["href"] for l in d.get("links", []) if l["rel"] == "next"), None)
        params = None
    return {t: h for t, (_, h) in best.items()}


def _download(href: str) -> Path:
    out = DEM_DIR / Path(href).name
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        r = _session.get(href, timeout=120)
        r.raise_for_status()
        tmp = out.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
        tmp.write_bytes(r.content)
        os.replace(tmp, out)  # atomic; concurrent downloads of the same tile are harmless
    return out


def fetch_dem(bbox: BBox, res: float = 2.0) -> np.ndarray:
    """Elevation (m a.s.l., float32) on the grid of bbox at `res`; NaN = no data."""
    paths = [_download(h) for h in _items(bbox).values()]
    W, H = round(bbox.width / res), round(bbox.height / res)
    out = np.full((H, W), np.nan, dtype=np.float32)
    if not paths:
        return out
    srcs = [rasterio.open(p) for p in paths]
    try:
        mosaic, tr = merge(srcs, nodata=np.nan, dtype="float32")
    finally:
        for s in srcs:
            s.close()
    reproject(
        mosaic[0], out, src_transform=tr, src_crs=CRS,
        dst_transform=from_origin(bbox.xmin, bbox.ymax, res, res), dst_crs=CRS,
        src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear,
    )
    return out
