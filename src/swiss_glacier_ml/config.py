"""Paths and constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

CRS = "EPSG:2056"  # CH1903+ / LV95

GLAMOS_BASE = "https://doi.glamos.ch/data"
WMS_URL = "https://wms.geo.admin.ch/"
IDENTIFY_URL = "https://api3.geo.admin.ch/rest/services/api/MapServer/identify"

ORTHO_LAYER = "ch.swisstopo.swissimage-product"
ORTHO_META_LAYER = "ch.swisstopo.swissimage-product.metadata"
