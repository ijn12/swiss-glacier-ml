"""Spatial train/val/test split by blocks of tiles.

Tiles in the same 10.24 km block share a split, so neighbouring glaciers and
overlapping context do not leak between train and evaluation. Blocks are
assigned greedily (largest first) to the split furthest below its target
share of glacier area, which balances ice area rather than tile count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGETS = {"train": 0.70, "val": 0.10, "test": 0.20}


def assign_splits(index: pd.DataFrame, seed: int = 0, targets: dict[str, float] = TARGETS) -> pd.DataFrame:
    ok = index[index.status == "ok"].copy()
    ok["ice_px"] = (ok.ice_frac + ok.debris_frac) * ok.valid_frac
    blocks = ok.groupby("block").ice_px.sum()
    rng = np.random.default_rng(seed)
    # random tie-breaking, then largest blocks first
    order = blocks.sample(frac=1, random_state=int(rng.integers(1 << 31))).sort_values(ascending=False, kind="stable")
    total = blocks.sum()
    have = {k: 0.0 for k in targets}
    assign = {}
    for b, v in order.items():
        k = min(targets, key=lambda s: have[s] / total - targets[s])
        assign[b] = k
        have[k] += v
    ok["split"] = ok.block.map(assign)
    return ok.drop(columns="ice_px")
