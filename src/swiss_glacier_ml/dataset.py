"""Training tiles: orthophoto + DEM + SGI2016 label, matched by flight year.

Each tile is T x T metres on a fixed grid in LV95. Per tile:

- label year Y: area-weighted mode of SGI2016 `year_ref` of glaciers in the tile;
- display year: the WMS display year whose per-pixel flight year equals Y over
  the largest fraction of the tile;
- valid mask: pixels with image data, flight year == Y, and not within
  `CONFLICT_BUFFER` m of a glacier mapped from a different year.

Outputs (data/processed/tiles/):
  {tile_id}.tif      uint8 1 m: R, G, B, label (0 none, 1 ice, 2 debris-covered ice), valid
  {tile_id}_dem.tif  float32 2 m elevation
  index.parquet      one row per tile
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin

from .config import PROCESSED
from .dem import fetch_dem
from .imagery import BBox, fetch_ortho, flightyear_raster, ortho_footprints, write_geotiff

TILE_M = 2048
RES = 1.0
DEM_RES = 2.0
BLOCK_TILES = 5  # spatial CV block = 5 x 5 tiles (10.24 km)
CONFLICT_BUFFER = 50.0
MIN_FY_SHARE = 0.5
TILE_DIR = PROCESSED / "tiles"


@dataclass
class TileRecord:
    tile_id: str
    x0: float
    y0: float
    block: str
    label_year: int
    display_year: int
    fy_share: float
    valid_frac: float
    ice_frac: float
    debris_frac: float
    sgi_ids: str
    status: str


def tile_grid(glaciers: gpd.GeoDataFrame, min_area_km2: float = 0.5, buffer: float = 300.0) -> list[tuple[float, float]]:
    """Lower-left corners of grid tiles intersecting the buffered bboxes of selected glaciers."""
    sel = glaciers[glaciers.area_km2 >= min_area_km2]
    aoi = shapely.union_all([shapely.box(*g.buffer(buffer).bounds) for g in sel.geometry])
    x0, y0, x1, y1 = aoi.bounds
    xs = np.arange(np.floor(x0 / TILE_M) * TILE_M, x1, TILE_M)
    ys = np.arange(np.floor(y0 / TILE_M) * TILE_M, y1, TILE_M)
    return [(x, y) for x in xs for y in ys if aoi.intersects(shapely.box(x, y, x + TILE_M, y + TILE_M))]


def _rasterize(geoms, shape, transform, value=1) -> np.ndarray:
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, dtype=np.uint8)
    return rasterize(((g, value) for g in geoms), out_shape=shape, transform=transform, fill=0, dtype="uint8")


def build_tile(x0: float, y0: float, glaciers: gpd.GeoDataFrame, debris: gpd.GeoDataFrame, overwrite: bool = False) -> TileRecord:
    tile_id = f"{int(x0)}_{int(y0)}"
    bb = BBox(x0, y0, x0 + TILE_M, y0 + TILE_M)
    block = f"{int(x0 // (TILE_M * BLOCK_TILES))}_{int(y0 // (TILE_M * BLOCK_TILES))}"
    meta_path = TILE_DIR / f"{tile_id}.json"
    if meta_path.exists() and not overwrite:
        return TileRecord(**json.loads(meta_path.read_text()))

    box = shapely.box(bb.xmin, bb.ymin, bb.xmax, bb.ymax)
    g = glaciers[glaciers.intersects(box)].copy()
    g["a_in"] = g.geometry.intersection(box).area
    rec = dict(tile_id=tile_id, x0=x0, y0=y0, block=block, label_year=-1, display_year=-1,
               fy_share=0.0, valid_frac=0.0, ice_frac=0.0, debris_frac=0.0,
               sgi_ids=",".join(g.sgi_id), status="ok")

    if g.empty:
        # buffer-only tile: use the acquisition year of the nearest glacier
        near = glaciers.iloc[[glaciers.distance(box).argmin()]]
        Y = int(near.year_ref.iloc[0])
    else:
        Y = int(g.groupby("year_ref").a_in.sum().idxmax())
    rec["label_year"] = Y

    fp = ortho_footprints(bb)
    if fp.empty:
        rec["status"] = "no_coverage"
        _write_meta(meta_path, rec)
        return TileRecord(**rec)
    shape = (round(TILE_M / RES),) * 2
    best_d, best_share, best_fy = None, 0.0, None
    for d in sorted(fp.display_year.unique()):
        fy = flightyear_raster(fp, d, bb, RES)
        share = float((fy == Y).mean())
        if share > best_share:
            best_d, best_share, best_fy = int(d), share, fy
    rec["display_year"], rec["fy_share"] = best_d or -1, best_share
    if best_d is None or best_share < MIN_FY_SHARE:
        rec["status"] = "no_matching_epoch"
        _write_meta(meta_path, rec)
        return TileRecord(**rec)

    rgba, transform = fetch_ortho(bb, best_d, RES)
    label = _rasterize(g.geometry, shape, transform, 1)
    d = debris[debris.intersects(box)]
    label[(_rasterize(d.geometry, shape, transform, 1) == 1) & (label == 1)] = 2  # debris only inside outlines

    other = g[g.year_ref != Y]
    conflict = _rasterize(other.geometry.buffer(CONFLICT_BUFFER), shape, transform, 1)
    valid = (rgba[3] > 0) & (best_fy == Y) & (conflict == 0)

    dem = fetch_dem(bb, DEM_RES)
    valid &= np.repeat(np.repeat(np.isfinite(dem), 2, 0), 2, 1)[: shape[0], : shape[1]]

    write_geotiff(TILE_DIR / f"{tile_id}.tif", np.stack([rgba[0], rgba[1], rgba[2], label, valid.astype(np.uint8)]), transform)
    write_geotiff(TILE_DIR / f"{tile_id}_dem.tif", dem[None], from_origin(bb.xmin, bb.ymax, DEM_RES, DEM_RES), nodata=np.nan)

    v = valid.sum()
    rec.update(
        valid_frac=float(valid.mean()),
        ice_frac=float(((label == 1) & valid).sum() / max(v, 1)),
        debris_frac=float(((label == 2) & valid).sum() / max(v, 1)),
    )
    _write_meta(meta_path, rec)
    return TileRecord(**rec)


def _write_meta(path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


def load_index() -> pd.DataFrame:
    return pd.read_parquet(TILE_DIR / "index.parquet")


def write_index(records: list[TileRecord]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in records])
    df.to_parquet(TILE_DIR / "index.parquet", index=False)
    return df


def build_inventory_tile(x0: float, y0: float, inventory: gpd.GeoDataFrame, year: int, tol: int,
                         out_dir, overwrite: bool = False) -> dict:
    """Evaluation tile for an inventory with a nominal year (SGI1973, SGI2010).

    Picks the display year maximising the share of pixels flown within
    `year` ± `tol`; valid = image data, |flight year - year| <= tol, DEM present.
    Label: 1 = glacier (these inventories have no debris class).
    Writes {tile_id}.tif (R, G, B, label, valid, flightyear - 1900) and reuses the
    DEM of the training tile store.
    """
    tile_id = f"{int(x0)}_{int(y0)}"
    meta_path = out_dir / f"{tile_id}.json"
    if meta_path.exists() and not overwrite:
        return json.loads(meta_path.read_text())
    bb = BBox(x0, y0, x0 + TILE_M, y0 + TILE_M)
    box = shapely.box(bb.xmin, bb.ymin, bb.xmax, bb.ymax)
    rec = dict(tile_id=tile_id, x0=x0, y0=y0, year=year, display_year=-1, share=0.0,
               valid_frac=0.0, ice_frac=0.0, status="ok")
    fp = ortho_footprints(bb)
    if fp.empty:
        rec["status"] = "no_coverage"
        _write_meta(meta_path, rec)
        return rec
    best = (None, 0.0, None)
    for d in sorted(fp.display_year.unique()):
        fy = flightyear_raster(fp, d, bb, RES)
        share = float((np.abs(fy.astype(int) - year) <= tol).mean())
        if share > best[1]:
            best = (int(d), share, fy)
    d, share, fy = best
    rec["display_year"], rec["share"] = d or -1, share
    if d is None or share < 0.25:
        rec["status"] = "no_matching_epoch"
        _write_meta(meta_path, rec)
        return rec
    rgba, transform = fetch_ortho(bb, d, RES)
    shape = (round(TILE_M / RES),) * 2
    g = inventory[inventory.intersects(box)]
    label = _rasterize(g.geometry, shape, transform, 1)
    valid = (rgba[3] > 0) & (np.abs(fy.astype(int) - year) <= tol)
    with rasterio.open(TILE_DIR / f"{tile_id}_dem.tif") as ds:
        dem_ok = np.isfinite(ds.read(1))
    valid &= np.repeat(np.repeat(dem_ok, 2, 0), 2, 1)[: shape[0], : shape[1]]
    fy8 = np.clip(fy.astype(int) - 1900, 0, 255).astype(np.uint8)
    write_geotiff(out_dir / f"{tile_id}.tif",
                  np.stack([rgba[0], rgba[1], rgba[2], label, valid.astype(np.uint8), fy8]), transform)
    v = valid.sum()
    rec.update(valid_frac=float(valid.mean()), ice_frac=float((label.astype(bool) & valid).sum() / max(v, 1)))
    _write_meta(meta_path, rec)
    return rec
