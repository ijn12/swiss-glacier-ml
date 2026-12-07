"""Evaluate trained runs on SGI2016 (spatial test split) and on the temporal
sets SGI1973 / SGI2010.

Metrics are pixel counts pooled over tiles, binary glacier (ice ∪ debris),
on valid pixels only. For temporal sets two subsets are reported:
  test_blocks : tiles in spatial test blocks (unseen location and unseen epoch)
  all_blocks  : all tiles (unseen epoch only)
Persistence baseline: the SGI2016 mask used as prediction for the earlier date.

Usage: uv run python scripts/evaluate.py gray_dem gray rgb_dem
"""

import argparse
import json

import numpy as np
import pandas as pd
import rasterio
import torch

from swiss_glacier_ml.config import PROCESSED, ROOT
from swiss_glacier_ml.model import Confusion, build_model, predict_probs
from swiss_glacier_ml.torchdata import IGNORE, channel_count, load_tile, make_input


def eval_tiles(inv_year: int | None):
    """Yield (tile_id, split, tile dict for make_input, target) for a set."""
    split = pd.read_csv(ROOT / "runs" / "gray_dem" / "split.csv").set_index("tile_id").split
    if inv_year is None:
        for tid in split[split == "test"].index:
            t = load_tile(tid)
            yield tid, "test", t, np.asarray(t["target"])
        return
    d = PROCESSED / f"eval_sgi{inv_year}"
    idx = pd.read_parquet(d / "index.parquet").query("status == 'ok'")
    for tid in idx.tile_id:
        if tid not in split.index:
            continue
        with rasterio.open(d / f"{tid}.tif") as ds:
            a = ds.read()
        base = load_tile(tid)
        target = a[3].copy()
        target[a[4] == 0] = IGNORE
        yield tid, split[tid], {"rgb": a[:3], "elev": base["elev"], "slope": base["slope"]}, target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ckpt", default="best.pt")
    args = ap.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    models = {}
    for r in args.runs:
        cfg = json.loads((ROOT / "runs" / r / "config.json").read_text())
        ch = tuple(cfg["channels"])
        m = build_model(channel_count(ch), cfg["encoder"], weights=None)
        m.load_state_dict(torch.load(ROOT / "runs" / r / args.ckpt, map_location="cpu"))
        models[r] = (m.to(device).eval(), ch)

    rows = []
    for name, inv_year in (("SGI2016", None), ("SGI1973", 1973), ("SGI2010", 2010)):
        conf = {(r, s): Confusion() for r in list(models) + ["persistence_2016"] for s in ("test_blocks", "all_blocks")}
        n = 0
        for tid, sp, tile, target in eval_tiles(inv_year):
            n += 1
            subsets = ["all_blocks"] + (["test_blocks"] if sp == "test" else [])
            if inv_year is not None:
                pers = np.asarray(load_tile(tid)["target"]).copy()
                pers[pers == IGNORE] = 0  # outside SGI2016-valid area: assume no ice
                for s in subsets:
                    conf[("persistence_2016", s)].update(pers, target)
            for r, (m, ch) in models.items():
                pred = predict_probs(m, make_input(tile, ch), device).argmax(0)
                for s in subsets:
                    conf[(r, s)].update(pred, target)
        for (r, s), c in conf.items():
            if c.tp + c.fn == 0 or (inv_year is None and s == "all_blocks") or (inv_year is None and r == "persistence_2016"):
                continue
            rows.append({"set": name, "subset": s, "model": r, "tiles": n} | {k: round(v, 4) for k, v in c.summary().items() if k != "debris_iou"})
        print(name, "done", flush=True)

    df = pd.DataFrame(rows)
    out = ROOT / "runs" / "evaluation.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
