"""Train a U-Net on SGI2016 tiles with a spatial block split.

Usage:
  uv run python scripts/train.py --name gray_dem --channels gray,elev,slope
  uv run python scripts/train.py --name gray --channels gray
"""

import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from swiss_glacier_ml import dataset
from swiss_glacier_ml.config import ROOT
from swiss_glacier_ml.model import Confusion, build_model, loss_fn, predict_probs
from swiss_glacier_ml.split import assign_splits
from swiss_glacier_ml.torchdata import TileCrops, channel_count, load_tile, make_input


def evaluate(model, tiles, channels, device) -> dict:
    conf = Confusion()
    for tid in tiles:
        tile = load_tile(tid)
        p = predict_probs(model, make_input(tile, channels), device)
        conf.update(p.argmax(0), np.asarray(tile["target"]))
    return conf.summary()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--channels", default="gray,elev,slope")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--samples-per-tile", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="bf16 autocast")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    channels = tuple(args.channels.split(","))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)

    idx = assign_splits(dataset.load_index(), seed=0)
    idx.to_csv(out / "split.csv", index=False)
    tr, va = idx[idx.split == "train"], idx[idx.split == "val"]
    print(idx.groupby("split").agg(tiles=("tile_id", "size"), blocks=("block", "nunique")).to_string())

    ds = TileCrops(tr, channels, samples_per_tile=args.samples_per_tile, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    persistent_workers=True, drop_last=True)
    model = build_model(channel_count(channels), args.encoder).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl), pct_start=0.1)

    log, best = [], -1.0
    (out / "config.json").write_text(json.dumps(vars(args) | {"channels": channels}, indent=1))
    for ep in range(args.epochs):
        ds.epoch = ep
        model.train()
        t0, losses = time.time(), []
        for x, t in dl:
            x, t = x.to(device), t.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
                loss = loss_fn(model(x), t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        rec = {"epoch": ep, "loss": float(np.mean(losses)), "sec": round(time.time() - t0)}
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            rec |= {f"val_{k}": v for k, v in evaluate(model, va.tile_id, channels, device).items()}
            if rec["val_iou"] > best:
                best = rec["val_iou"]
                torch.save(model.state_dict(), out / "best.pt")
        torch.save(model.state_dict(), out / "last.pt")
        log.append(rec)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        (out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
