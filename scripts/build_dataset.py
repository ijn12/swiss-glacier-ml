"""Build training tiles from SGI2016 + matching orthophoto epoch + swissALTI3D.

Usage: uv run python scripts/build_dataset.py [--limit N] [--workers 6]
Resumable: finished tiles are skipped.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from swiss_glacier_ml import dataset, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-area", type=float, default=0.5, help="km2, glacier selection")
    args = ap.parse_args()

    glaciers = labels.load_inventory(2016)
    debris = labels.load_debris_2016()
    grid = dataset.tile_grid(glaciers, args.min_area)[: args.limit]
    print(f"{len(grid)} tiles")

    records, errors = [], []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(dataset.build_tile, x, y, glaciers, debris): (x, y) for x, y in grid}
        for f in tqdm(as_completed(futs), total=len(futs)):
            try:
                records.append(f.result())
            except Exception as e:  # network errors: report, rerun resumes
                errors.append((futs[f], repr(e)))
    df = dataset.write_index(records)
    print(df.status.value_counts().to_string())
    ok = df[df.status == "ok"]
    print(f"valid km2: {(ok.valid_frac * dataset.TILE_M**2).sum() / 1e6:.0f}, "
          f"ice share (valid px): {(ok.ice_frac * ok.valid_frac).sum() / ok.valid_frac.sum():.3f}")
    for e in errors[:10]:
        print("ERROR", e)
    print(f"{len(errors)} errors")


if __name__ == "__main__":
    main()
