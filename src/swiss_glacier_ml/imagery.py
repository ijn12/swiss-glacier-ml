"""swisstopo historical orthophotos (SWISSIMAGE Zeitreise) via WMS.

The WMS layer is indexed by a *display year*: for display year Y it shows,
per map sheet, the most recent flight at or before Y. Real acquisition
years ("flightyear") come from the metadata layer and are what all analyses
must use. Source: (c) swisstopo, open government data.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.features import rasterize
from rasterio.transform import from_origin

from .config import CRS, IDENTIFY_URL, ORTHO_LAYER, ORTHO_META_LAYER, WMS_URL

MAX_PX = 4000  # verified WMS request size limit that still returns full images

_session = requests.Session()


@dataclass(frozen=True)
class BBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @classmethod
    def around(cls, geom, buffer: float = 0.0, snap: float = 10.0) -> "BBox":
        x0, y0, x1, y1 = geom.buffer(buffer).bounds
        f = lambda v, fn: fn(v / snap) * snap
        return cls(f(x0, np.floor), f(y0, np.floor), f(x1, np.ceil), f(y1, np.ceil))

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin


def ortho_footprints(bbox: BBox) -> gpd.GeoDataFrame:
    """Map-sheet footprints (one row per display year x sheet) intersecting bbox.

    A display year can combine sheets flown in different years, so the
    acquisition year must be resolved per pixel (see `flightyear_raster`).
    """
    feats, offset = [], 0
    while True:
        r = _session.get(
            IDENTIFY_URL,
            params={
                "geometryType": "esriGeometryEnvelope",
                "geometry": f"{bbox.xmin},{bbox.ymin},{bbox.xmax},{bbox.ymax}",
                "sr": 2056,
                "layers": f"all:{ORTHO_META_LAYER}",
                "tolerance": 0,
                "returnGeometry": "true",
                "geometryFormat": "geojson",
                "limit": 200,
                "offset": offset,
            },
            timeout=60,
        )
        r.raise_for_status()
        res = r.json()["results"]
        feats += [{"type": "Feature", "geometry": x["geometry"], "properties": x["properties"]} for x in res]
        if len(res) < 200:
            break
        offset += 200
    if not feats:
        return gpd.GeoDataFrame(geometry=[], crs=CRS)
    gdf = gpd.GeoDataFrame.from_features(feats, crs=CRS)
    gdf = gdf.rename(columns={"bgdi_flugjahr": "display_year"})
    gdf["gsd_m"] = gdf["gsd"].str.extract(r"(\d+)").astype(float) / 100
    return gdf[["display_year", "flightyear", "gsd_m", "colormode", "kbnum", "geometry"]]


def epochs(footprints: gpd.GeoDataFrame, aoi) -> pd.DataFrame:
    """Distinct acquisition epochs over an area of interest (shapely geometry).

    For each display year, the dominant flight year is the one covering the
    largest share of `aoi`. Display years are reduced to one per dominant
    flight year (the one with the highest share). Columns: flightyear,
    display_year, share (fraction of aoi acquired in flightyear), colormode,
    gsd_m (coarsest).
    """
    fp = footprints.copy()
    fp["a"] = fp.geometry.intersection(aoi).area
    fp = fp[fp.a > 0]
    total = aoi.area
    per = fp.groupby(["display_year", "flightyear"]).agg(
        a=("a", "sum"), colormode=("colormode", "first"), gsd_m=("gsd_m", "max")
    ).reset_index()
    per["share"] = per.a / total
    dom = per.sort_values("share").groupby("display_year").tail(1)
    best = dom.sort_values(["share", "display_year"], ascending=[False, True]).groupby("flightyear").head(1)
    return best.sort_values("flightyear")[["flightyear", "display_year", "share", "colormode", "gsd_m"]].reset_index(drop=True)


def flightyear_raster(footprints: gpd.GeoDataFrame, display_year: int, bbox: BBox, res: float) -> np.ndarray:
    """Per-pixel acquisition year for one display year (0 = no coverage)."""
    fp = footprints[footprints.display_year == display_year]
    W, H = round(bbox.width / res), round(bbox.height / res)
    if fp.empty:
        return np.zeros((H, W), dtype=np.int16)
    return rasterize(
        zip(fp.geometry, fp.flightyear.astype(int)),
        out_shape=(H, W),
        transform=from_origin(bbox.xmin, bbox.ymax, res, res),
        fill=0,
        dtype="int16",
    )


def _getmap(b: BBox, w: int, h: int, display_year: int) -> np.ndarray:
    r = _session.get(
        WMS_URL,
        params={
            "SERVICE": "WMS",
            "VERSION": "1.3.0",
            "REQUEST": "GetMap",
            "LAYERS": ORTHO_LAYER,
            "STYLES": "",
            "CRS": CRS,
            "BBOX": f"{b.xmin},{b.ymin},{b.xmax},{b.ymax}",
            "WIDTH": w,
            "HEIGHT": h,
            "FORMAT": "image/png",
            "TRANSPARENT": "true",
            "TIME": display_year,
        },
        timeout=180,
    )
    r.raise_for_status()
    if not r.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError(f"WMS error: {r.text[:300]}")
    with rasterio.MemoryFile(io.BytesIO(r.content)) as mf, mf.open() as ds:
        a = ds.read()
    if a.shape[0] == 3:  # no alpha returned
        a = np.concatenate([a, np.full_like(a[:1], 255)])
    return a  # (4, h, w) RGBA uint8


def fetch_ortho(bbox: BBox, display_year: int, res: float = 1.0) -> tuple[np.ndarray, rasterio.Affine]:
    """RGBA orthophoto for bbox at `res` metres; alpha 0 marks no data."""
    W, H = round(bbox.width / res), round(bbox.height / res)
    out = np.zeros((4, H, W), dtype=np.uint8)
    for r0 in range(0, H, MAX_PX):
        for c0 in range(0, W, MAX_PX):
            h, w = min(MAX_PX, H - r0), min(MAX_PX, W - c0)
            sub = BBox(
                bbox.xmin + c0 * res,
                bbox.ymax - (r0 + h) * res,
                bbox.xmin + (c0 + w) * res,
                bbox.ymax - r0 * res,
            )
            out[:, r0 : r0 + h, c0 : c0 + w] = _getmap(sub, w, h, display_year)
    return out, from_origin(bbox.xmin, bbox.ymax, res, res)


def write_geotiff(path: Path, arr: np.ndarray, transform, nodata=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[-2], width=arr.shape[-1],
        count=arr.shape[0], dtype=arr.dtype, crs=CRS, transform=transform,
        compress="deflate", tiled=True, nodata=nodata,
    ) as ds:
        ds.write(arr)
