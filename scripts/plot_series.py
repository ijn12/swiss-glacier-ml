"""Figures and an animated outline page for one glacier's predicted time series.

Usage: uv run python scripts/plot_series.py B43-03 --run gray_dem --bg-year 2020
Outputs:
  docs/figures/series_{id}.png    area vs. time (model, SGI) and GLAMOS cumulative length change
  docs/figures/outlines_{id}.png  outlines coloured by flight year on the latest orthophoto
  docs/anim/{id}.html             self-contained animation (SVG outlines over orthophoto)
"""

import argparse
import base64
import io
import json

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from PIL import Image

from swiss_glacier_ml import labels
from swiss_glacier_ml.config import PROCESSED, ROOT
from swiss_glacier_ml.imagery import BBox, fetch_ortho

INV_YEARS = (1850, 1931, 1973, 2010, 2016)


def year_colors(years):
    lo, hi = min(years), max(years)
    return {y: cm.Oranges(0.35 + 0.65 * (y - lo) / max(hi - lo, 1)) for y in years}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sgi_id")
    ap.add_argument("--run", default="gray_dem")
    ap.add_argument("--bg-year", type=int, default=2020, help="display year of background orthophoto")
    ap.add_argument("--bg-res", type=float, default=4.0)
    args = ap.parse_args()

    d = PROCESSED / "series" / args.run / args.sgi_id
    areas = pd.read_csv(d / "areas.csv")
    outl = gpd.read_file(d / "outlines.geojson")
    roi = gpd.read_file(d / "roi.geojson").geometry.iloc[0]
    name = labels.load_inventory(2016).set_index("sgi_id").loc[args.sgi_id, "name"] or args.sgi_id
    inv = {y: labels.load_inventory(y).geometry.intersection(roi).area.sum() / 1e6 for y in INV_YEARS}
    inv_year_ref = {1931: 1931, 1850: 1850}

    # ---- area + length change -------------------------------------------------
    lc = labels.load_table("lengthchange").query("sgi_id == @args.sgi_id").sort_values("date_end")
    lc = lc[lc.date_end.dt.year >= 1950]
    lc["cum"] = lc.dL.fillna(0).cumsum()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, constrained_layout=True,
                                 gridspec_kw={"height_ratios": [3, 2]})
    for mode, mk in (("BW", "o"), ("RGB", "s")):
        s = areas[areas.colormode == mode]
        a1.plot(s.flightyear, s.area_km2, mk, color="#c2410c", ms=6, label=f"U-Net ({mode} orthophoto)")
    a1.plot(areas.flightyear, areas.area_km2, "-", color="#c2410c", lw=1, alpha=0.5)
    iy = [y for y in INV_YEARS if y >= 1950]
    a1.plot(iy, [inv[y] for y in iy], "D", color="#334155", ms=6, mfc="none", mew=1.5, label="SGI inventory")
    for r in areas.itertuples():
        if r.coverage < 0.97:
            a1.annotate(f"{r.coverage:.0%}", (r.flightyear, r.area_km2), textcoords="offset points",
                        xytext=(0, -14), ha="center", fontsize=7, color="#64748b")
    a1.set_ylabel("Area within ROI [km²]")
    a1.legend(frameon=False, fontsize=8, loc="upper right")
    a1.grid(alpha=0.25)
    a1.set_title(f"{name} ({args.sgi_id}). Grey labels: image coverage of ROI where < 97 %.", fontsize=9, loc="left")
    if len(lc):
        base = lc.cum.iloc[0] - lc.dL.fillna(0).iloc[0]
        a2.step(lc.date_end.dt.year, lc.cum - base, where="post", color="#334155", lw=1.2)
        a2.set_ylabel("Cumulative length\nchange since 1950 [m]")
        a2.set_title("GLAMOS in-situ length change", fontsize=9, loc="left")
    a2.grid(alpha=0.25)
    a2.set_xlabel("Year")
    out_fig = ROOT / "docs" / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig / f"series_{args.sgi_id}.png", dpi=150)
    plt.close(fig)

    # ---- outlines on background --------------------------------------------------
    bb = BBox.around(roi, buffer=200, snap=args.bg_res * 8)
    rgba, _ = fetch_ortho(bb, args.bg_year, args.bg_res)
    img = np.moveaxis(rgba[:3], 0, -1)
    cols = year_colors(outl.flightyear.tolist())
    fig, ax = plt.subplots(figsize=(6, 6 * bb.height / bb.width), constrained_layout=True)
    ax.imshow(img, extent=(bb.xmin, bb.xmax, bb.ymin, bb.ymax))
    gpd.GeoSeries([roi]).boundary.plot(ax=ax, color="white", lw=0.6, ls="--")
    for r in outl.sort_values("flightyear").itertuples():
        gpd.GeoSeries([r.geometry]).boundary.plot(ax=ax, color=cols[r.flightyear], lw=1.0)
    handles = [plt.Line2D([], [], color=cols[y], lw=2, label=str(y)) for y in sorted(cols)]
    ax.legend(handles=handles, fontsize=7, loc="upper left", frameon=True, framealpha=0.85, title="Flight year", title_fontsize=7)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel(""), ax.set_ylabel("")
    ax.set_title(f"Predicted outlines, {name}.\nBackground: orthophoto {args.bg_year} (© swisstopo). Dashed: ROI.",
                 fontsize=8, loc="left")
    fig.savefig(out_fig / f"outlines_{args.sgi_id}.png", dpi=150)
    plt.close(fig)

    # ---- animation page -------------------------------------------------------------
    W, H = img.shape[1], img.shape[0]
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=82)
    bg = base64.b64encode(buf.getvalue()).decode()

    def to_path(geom):
        parts = []
        geom = geom.simplify(args.bg_res, preserve_topology=True)
        polys = [g for g in getattr(geom, "geoms", [geom]) if g.area >= 400]  # drop < 400 m2 specks
        for p in polys:
            for ring in [p.exterior, *p.interiors]:
                xy = np.asarray(ring.coords)
                px = (xy[:, 0] - bb.xmin) / args.bg_res
                py = (bb.ymax - xy[:, 1]) / args.bg_res
                parts.append("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in zip(px, py)) + "Z")
        return "".join(parts)

    frames = [{"year": int(r.flightyear), "path": to_path(r.geometry)}
              for r in outl.sort_values("flightyear").itertuples() if not r.geometry.is_empty]
    series = areas[["flightyear", "area_km2", "colormode", "coverage"]].to_dict("records")
    html = (ROOT / "scripts" / "templates" / "anim.html").read_text()
    html = (html.replace("__TITLE__", f"{name} ({args.sgi_id})")
                .replace("__W__", str(W)).replace("__H__", str(H))
                .replace("__BG__", bg).replace("__BGYEAR__", str(args.bg_year))
                .replace("__FRAMES__", json.dumps(frames)).replace("__SERIES__", json.dumps(series))
                .replace("__INV__", json.dumps({str(y): round(inv[y], 3) for y in iy}))
                .replace("__RUN__", args.run))
    out_anim = ROOT / "docs" / "anim"
    out_anim.mkdir(parents=True, exist_ok=True)
    (out_anim / f"{args.sgi_id}.html").write_text(html)
    print(out_fig / f"series_{args.sgi_id}.png", out_fig / f"outlines_{args.sgi_id}.png", out_anim / f"{args.sgi_id}.html")


if __name__ == "__main__":
    main()
