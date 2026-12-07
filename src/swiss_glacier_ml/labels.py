"""Swiss Glacier Inventory (SGI) outlines and GLAMOS tables.

Source: GLAMOS, Glacier Monitoring Switzerland (https://www.glamos.ch).
Free for scientific and non-commercial use with citation; the data are
downloaded at runtime and not redistributed in this repository.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

from .config import CRS, GLAMOS_BASE, RAW

GLAMOS_DIR = RAW / "glamos"

INVENTORIES = {
    1850: ("inventory/inventory_sgi1850_r1992.zip", "SGI_1850.shp"),
    1931: ("inventory/inventory_sgi1931_r2022.zip", "SGI_1931.shp"),
    1973: ("inventory/inventory_sgi1973_r1976.zip", "SGI_1973.shp"),
    2010: ("inventory/inventory_sgi2010_r2010.zip", "SGI_2010.shp"),
    2016: ("inventory/inventory_sgi2016_r2020.zip", "SGI_2016_glaciers.shp"),
}

TABLES = {
    "lengthchange": "lengthchange/lengthchange.csv",
    "massbalance_observation": "massbalance/massbalance_observation.csv",
    "massbalance_fixdate": "massbalance/massbalance_fixdate.csv",
    "massbalance_elevationbins": "massbalance/massbalance_observation_elevationbins.csv",
    "volumechange": "volumechange/volumechange.csv",
    "glacier_list": "glacier_list/glacier_list.csv",
}


def download_all(force: bool = False) -> None:
    GLAMOS_DIR.mkdir(parents=True, exist_ok=True)
    for rel, _ in INVENTORIES.values():
        out = GLAMOS_DIR / Path(rel).stem
        if out.exists() and not force:
            continue
        r = requests.get(f"{GLAMOS_BASE}/{rel}", timeout=120)
        r.raise_for_status()
        zipfile.ZipFile(io.BytesIO(r.content)).extractall(out)
    for rel in TABLES.values():
        out = GLAMOS_DIR / Path(rel).name
        if out.exists() and not force:
            continue
        r = requests.get(f"{GLAMOS_BASE}/{rel}", timeout=120)
        r.raise_for_status()
        out.write_bytes(r.content)


def load_inventory(year: int) -> gpd.GeoDataFrame:
    """Glacier outlines of one inventory, in LV95, with harmonised columns.

    Columns: sgi_id, name (2016 only), year_ref (acquisition year), geometry.
    year_ref is per glacier for SGI2016 (2013-2018); for the other inventories
    it is the nominal inventory year.
    """
    rel, shp = INVENTORIES[year]
    gdf = gpd.read_file(GLAMOS_DIR / Path(rel).stem / shp)
    # SGI1973/2010 ship an ESRI LV95 WKT without EPSG code; SGI1931 is LV03.
    if gdf.crs is None or gdf.crs.to_epsg() is None:
        gdf = gdf.set_crs(CRS, allow_override=True)
    gdf = gdf.to_crs(CRS)

    if year == 2016:
        out = gdf.rename(columns={"sgi-id": "sgi_id", "year_acq": "year_ref"})
        out = out[["sgi_id", "name", "year_ref", "geometry"]]
    else:
        out = gdf.rename(columns={"SGI": "sgi_id"})[["sgi_id", "geometry"]].copy()
        out["name"] = None
        out["year_ref"] = year
        if year == 1931 and "date" in gdf:
            out["year_ref"] = pd.to_datetime(gdf["date"], errors="coerce").dt.year.fillna(1931).astype(int)
    out["geometry"] = out.geometry.make_valid()
    out["area_km2"] = out.geometry.area / 1e6
    out["inventory"] = year
    return gpd.GeoDataFrame(out, geometry="geometry", crs=CRS)


def load_debris_2016() -> gpd.GeoDataFrame:
    """SGI2016 debris-cover polygons (subset of the glacier outlines)."""
    rel, _ = INVENTORIES[2016]
    gdf = gpd.read_file(GLAMOS_DIR / Path(rel).stem / "SGI_2016_debriscover.shp").to_crs(CRS)
    gdf = gdf.rename(columns={"sgi-id": "sgi_id", "year_acq": "year_ref"})
    gdf["geometry"] = gdf.geometry.make_valid()
    return gdf[["sgi_id", "year_ref", "geometry"]]


def load_table(name: str) -> pd.DataFrame:
    """GLAMOS CSV table with short column names (e.g. dL, Ba, ELA).

    File layout: citation block, then three header rows (long name, short name,
    unit), then data. Trailing fields beyond the header (source references,
    which may contain commas) are joined into `reference`.
    """
    path = GLAMOS_DIR / Path(TABLES[name]).name
    lines = path.read_text(encoding="utf-8").splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.lower().startswith(("glacier name", "sgi-id")))
    if lines[hdr].lower().startswith("sgi-id"):  # volumechange: one name row + one unit row
        cols = ["sgi_id"] + [c.strip() for c in lines[hdr].split(",")[1:]]
        cols = ["glacier_name" if c == "Name" else c for c in cols]
        first = hdr + 2
    else:
        long_names = [c.strip() for c in lines[hdr].split(",")]
        short = [c.strip() for c in lines[hdr + 1].split(",")]
        # Prefer the short name; fall back to the long name when the short
        # one is empty, contains spaces or is not unique.
        cols = ["glacier_name", "sgi_id"] + [
            s if s and " " not in s and short.count(s) == 1 else l.replace(" ", "_")
            for s, l in zip(short[2:], long_names[2:])
        ]
        first = hdr + 3
    n = len(cols)
    rows = []
    for line in lines[first:]:
        if not line.strip():
            continue
        f = line.split(",")
        rows.append(f[:n] + [""] * (n - len(f)) + [",".join(f[n:]).strip()])
    df = pd.DataFrame(rows, columns=cols + ["reference"])
    for c in df.columns:
        if c.startswith("date") and name != "volumechange":  # volumechange uses yyyymmdd with 9999 = unknown
            df[c] = pd.to_datetime(df[c], errors="coerce")
        elif c not in ("glacier_name", "sgi_id", "observer", "reference") and not c.startswith(("quality", "source")):
            df[c] = pd.to_numeric(df[c].replace({"": None, "NaN": None}), errors="coerce")
    return df
