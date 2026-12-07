"""Predict glacier outlines for every available epoch of one or more glaciers.

Usage: uv run python scripts/predict_glacier.py --run gray_dem B43-03 B36-26
Writes data/processed/series/{sgi_id}/{outlines.geojson, areas.csv, roi.geojson}.
"""

import argparse
import json

import geopandas as gpd
import torch

from swiss_glacier_ml import labels
from swiss_glacier_ml.config import CRS, PROCESSED, ROOT
from swiss_glacier_ml.model import build_model
from swiss_glacier_ml.timeseries import glacier_series
from swiss_glacier_ml.torchdata import channel_count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sgi_ids", nargs="+")
    ap.add_argument("--run", default="gray_dem")
    ap.add_argument("--ckpt", default="best.pt")
    args = ap.parse_args()

    cfg = json.loads((ROOT / "runs" / args.run / "config.json").read_text())
    channels = tuple(cfg["channels"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_model(channel_count(channels), cfg["encoder"], weights=None)
    model.load_state_dict(torch.load(ROOT / "runs" / args.run / args.ckpt, map_location="cpu"))
    model.to(device).eval()

    inv2016, inv1850 = labels.load_inventory(2016), labels.load_inventory(1850)
    for sid in args.sgi_ids:
        df, outlines, roi = glacier_series(sid, model, channels, device, inv2016, inv1850)
        out = PROCESSED / "series" / args.run / sid
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "areas.csv", index=False)
        outlines.to_file(out / "outlines.geojson", driver="GeoJSON")
        gpd.GeoDataFrame(geometry=[roi], crs=CRS).to_file(out / "roi.geojson", driver="GeoJSON")
        print(sid)
        print(df[["flightyear", "colormode", "coverage", "area_km2", "debris_km2", "mean_conf"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
