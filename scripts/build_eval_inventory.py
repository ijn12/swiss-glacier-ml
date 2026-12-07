"""Build temporal evaluation tiles for SGI1973 or SGI2010 on the training tile grid.

Usage: uv run python scripts/build_eval_inventory.py 1973 --tol 2
Only tiles that are 'ok' in the training index are processed (DEM is reused).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from swiss_glacier_ml import dataset, labels
from swiss_glacier_ml.config import PROCESSED


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("year", type=int, choices=[1973, 2010])
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out = PROCESSED / f"eval_sgi{args.year}"
    out.mkdir(parents=True, exist_ok=True)
    inv = labels.load_inventory(args.year)
    idx = dataset.load_index().query("status == 'ok'")
    recs = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(dataset.build_inventory_tile, r.x0, r.y0, inv, args.year, args.tol, out) for r in idx.itertuples()]
        for f in tqdm(as_completed(futs), total=len(futs)):
            recs.append(f.result())
    df = pd.DataFrame(recs)
    df.to_parquet(out / "index.parquet", index=False)
    print(df.status.value_counts().to_string())
    ok = df[df.status == "ok"]
    print(f"valid km2: {(ok.valid_frac * dataset.TILE_M**2).sum() / 1e6:.0f}, "
          f"ice share: {(ok.ice_frac * ok.valid_frac).sum() / ok.valid_frac.sum():.3f}")


if __name__ == "__main__":
    main()
