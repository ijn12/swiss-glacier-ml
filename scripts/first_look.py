"""Orthophoto epochs for one glacier with SGI outlines overlaid.

Usage: uv run python scripts/first_look.py B43-03 --res 2
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from swiss_glacier_ml import labels
from swiss_glacier_ml.config import ROOT
from swiss_glacier_ml.imagery import BBox, epochs, fetch_ortho, ortho_footprints

INVENTORY_YEARS = (1973, 2010, 2016)
MAX_DT = 4  # years between photo and inventory for an outline to be drawn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sgi_id")
    ap.add_argument("--res", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=6, help="number of epochs to show")
    args = ap.parse_args()

    inv = {y: labels.load_inventory(y) for y in INVENTORY_YEARS}
    g16 = inv[2016].set_index("sgi_id")
    glacier = g16.loc[args.sgi_id]
    bbox = BBox.around(glacier.geometry, buffer=400)

    fp = ortho_footprints(bbox)
    ep = epochs(fp, glacier.geometry)
    ep = ep[ep.share > 0.9]
    pick = ep.iloc[np.linspace(0, len(ep) - 1, min(args.n, len(ep))).round().astype(int)]

    ncol = 3
    nrow = int(np.ceil(len(pick) / ncol))
    aspect = bbox.height / bbox.width
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 10 / ncol * aspect * nrow + 0.6), constrained_layout=True)
    extent = (bbox.xmin, bbox.xmax, bbox.ymin, bbox.ymax)

    for ax, (_, e) in zip(axes.flat, pick.iterrows()):
        rgba, _ = fetch_ortho(bbox, int(e.display_year), args.res)
        img = np.moveaxis(rgba[:3], 0, -1)
        ax.imshow(img, extent=extent, interpolation="nearest")
        title = f"{int(e.flightyear)} ({e.colormode}, {e.gsd_m:g} m)"
        # nearest inventory within MAX_DT years
        dts = {y: abs(y - e.flightyear) for y in INVENTORY_YEARS}
        y_inv, dt = min(dts.items(), key=lambda kv: kv[1])
        if dt <= MAX_DT:
            sub = inv[y_inv].clip((bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax))
            sub.boundary.plot(ax=ax, color="#e8402c", linewidth=0.8)
            title += f" · SGI{y_inv}"
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlabel(""), ax.set_ylabel("")
    for ax in axes.flat[len(pick):]:
        ax.axis("off")

    name = glacier["name"] or args.sgi_id
    fig.suptitle(
        f"{name} ({args.sgi_id}): swisstopo orthophotos, resampled to {args.res:g} m. "
        f"Red: SGI outline if |Δt| ≤ {MAX_DT} yr.",
        fontsize=9, x=0.01, ha="left",
    )
    out = ROOT / "docs" / "figures" / f"first_look_{args.sgi_id}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
