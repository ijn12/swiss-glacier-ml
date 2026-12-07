"""Visual QA: tile image with SGI2016 label contours, invalid mask and DEM.

Usage: uv run python scripts/qa_tiles.py [tile_id ...] [--n 4]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap

from swiss_glacier_ml import dataset
from swiss_glacier_ml.config import ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tiles", nargs="*")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    idx = dataset.load_index()
    idx = idx[idx.status == "ok"]
    if args.tiles:
        rows = idx[idx.tile_id.isin(args.tiles)]
    else:
        rows = idx[idx.ice_frac > 0.05].sample(min(args.n, len(idx)), random_state=args.seed)

    fig, axes = plt.subplots(len(rows), 2, figsize=(9, 4.5 * len(rows)), constrained_layout=True, squeeze=False)
    for (ax_img, ax_dem), (_, r) in zip(axes, rows.iterrows()):
        with rasterio.open(dataset.TILE_DIR / f"{r.tile_id}.tif") as ds:
            a = ds.read()
        with rasterio.open(dataset.TILE_DIR / f"{r.tile_id}_dem.tif") as ds:
            dem = ds.read(1)
        rgb, lab, valid = np.moveaxis(a[:3], 0, -1), a[3], a[4]
        ax_img.imshow(rgb)
        ax_img.contour(lab >= 1, levels=[0.5], colors="#e8402c", linewidths=0.7)
        ax_img.contour(lab == 2, levels=[0.5], colors="#f2c200", linewidths=0.7)
        ax_img.imshow(np.ma.masked_where(valid == 1, valid), cmap=ListedColormap(["#1f4fd1"]), alpha=0.35)
        ax_img.set_title(
            f"{r.tile_id} · flight {r.label_year} (display {r.display_year}) · "
            f"valid {r.valid_frac:.0%} · ice {r.ice_frac:.0%}", fontsize=8, loc="left")
        im = ax_dem.imshow(dem, cmap="gray")
        fig.colorbar(im, ax=ax_dem, shrink=0.7, label="m a.s.l.")
        ax_dem.set_title("swissALTI3D 2 m", fontsize=8, loc="left")
        for ax in (ax_img, ax_dem):
            ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Red: SGI2016 outline. Yellow: debris cover. Blue: excluded (no data, other flight year, conflict buffer).",
                 fontsize=8, x=0.01, ha="left")
    out = ROOT / "docs" / "figures" / "qa_tiles.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
