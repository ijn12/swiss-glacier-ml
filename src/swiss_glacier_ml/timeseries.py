"""Per-glacier outline time series from all orthophoto epochs.

Region of interest (ROI): the SGI1850 extent intersecting the glacier's
SGI2016 outline (buffered by `ROI_BUFFER`), restricted to pixels whose nearest
SGI2016 glacier is the target. The nearest-glacier allocation approximates ice
divides between glaciers that were connected in 1850.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from scipy.ndimage import binary_opening, distance_transform_edt, zoom

from .config import CRS
from .dem import fetch_dem
from .imagery import BBox, epochs, fetch_ortho, flightyear_raster, ortho_footprints
from .model import predict_probs
from .torchdata import make_input, slope_deg

ROI_BUFFER = 200.0
MIN_COVERAGE = 0.9
RES = 1.0


def region_of_interest(sgi_id: str, inv2016: gpd.GeoDataFrame, inv1850: gpd.GeoDataFrame):
    """Candidate region (polygon) before nearest-glacier allocation."""
    g = inv2016.set_index("sgi_id").loc[sgi_id].geometry
    lia = inv1850[inv1850.intersects(g)]
    return shapely.union_all(list(lia.geometry) + [g]).buffer(ROI_BUFFER)


def allocation_mask(sgi_id: str, inv2016: gpd.GeoDataFrame, shape, transform) -> np.ndarray:
    """True where the nearest SGI2016 glacier is `sgi_id`."""
    ids = {sid: i + 1 for i, sid in enumerate(inv2016.sgi_id)}
    lab = rasterize(((geom, ids[sid]) for sid, geom in zip(inv2016.sgi_id, inv2016.geometry)),
                    out_shape=shape, transform=transform, fill=0, dtype="int32")
    _, (ri, ci) = distance_transform_edt(lab == 0, return_indices=True)
    return lab[ri, ci] == ids[sgi_id]


def glacier_series(sgi_id: str, model, channels, device, inv2016, inv1850, min_coverage=MIN_COVERAGE):
    roi = region_of_interest(sgi_id, inv2016, inv1850)
    bb = BBox.around(roi, buffer=0, snap=32)
    shape = (round(bb.height / RES), round(bb.width / RES))
    tr = from_origin(bb.xmin, bb.ymax, RES, RES)
    roi_mask = rasterize([(roi, 1)], out_shape=shape, transform=tr, fill=0, dtype="uint8").astype(bool)
    near = inv2016[inv2016.intersects(shapely.box(bb.xmin, bb.ymin, bb.xmax, bb.ymax).buffer(2000))]
    roi_mask &= allocation_mask(sgi_id, near, shape, tr)
    roi = shapely.union_all([shapely.geometry.shape(g) for g, v in shapes(roi_mask.astype(np.uint8), mask=roi_mask, transform=tr) if v == 1])

    dem2 = fetch_dem(bb, 2.0)
    fill = float(np.nanmean(dem2))
    dem = zoom(np.nan_to_num(dem2, nan=fill), 2.0, order=1)[: shape[0], : shape[1]].astype(np.float32)
    tile_base = {"elev": ((dem - 2800.0) / 800.0), "slope": slope_deg(dem) / 90.0}

    fp = ortho_footprints(bb)
    ep = epochs(fp, roi.buffer(0))
    rows, outlines = [], []
    for e in ep.itertuples():
        fy = flightyear_raster(fp, e.display_year, bb, RES)
        cover = (fy == e.flightyear) & roi_mask
        coverage = cover.sum() / roi_mask.sum()
        if coverage < min_coverage:
            continue
        rgba, _ = fetch_ortho(bb, int(e.display_year), RES)
        valid = cover & (rgba[3] > 0)
        x = make_input({"rgb": rgba[:3], **tile_base}, channels)
        prob = predict_probs(model, x, device)
        p_glacier = prob[1] + prob[2]
        mask = binary_opening(p_glacier > 0.5, iterations=2) & valid
        geoms = [shapely.geometry.shape(s) for s, v in shapes(mask.astype(np.uint8), mask=mask, transform=tr) if v == 1]
        poly = shapely.union_all(geoms) if geoms else shapely.Polygon()
        poly = poly.simplify(RES, preserve_topology=True)
        rows.append({
            "sgi_id": sgi_id, "flightyear": int(e.flightyear), "display_year": int(e.display_year),
            "colormode": e.colormode, "coverage": float(coverage),
            "area_km2": float(mask.sum() * RES * RES / 1e6),
            "debris_km2": float(((prob[2] > prob[1]) & mask).sum() * RES * RES / 1e6),
            "mean_conf": float(np.abs(p_glacier[valid] - 0.5).mean() * 2),
        })
        outlines.append({"flightyear": int(e.flightyear), "geometry": poly})
    df = pd.DataFrame(rows)
    gdf = gpd.GeoDataFrame(outlines, geometry="geometry", crs=CRS) if outlines else gpd.GeoDataFrame(geometry=[], crs=CRS)
    return df, gdf, roi
