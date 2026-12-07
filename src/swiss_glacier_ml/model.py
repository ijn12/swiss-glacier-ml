"""Model, loss, sliding-window inference and metrics."""

from __future__ import annotations

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from .torchdata import IGNORE


def build_model(in_channels: int, encoder: str = "resnet34", weights: str | None = "imagenet") -> torch.nn.Module:
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=in_channels, classes=3)


def loss_fn(logits: torch.Tensor, target: torch.Tensor, dice_weight: float = 1.0) -> torch.Tensor:
    """Cross-entropy over {bg, ice, debris} + soft Dice on glacier = ice ∪ debris."""
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    valid = (target != IGNORE).float()
    p = logits.softmax(1)
    pg = (p[:, 1] + p[:, 2]) * valid
    tg = ((target == 1) | (target == 2)).float() * valid
    inter = (pg * tg).sum()
    dice = 1 - (2 * inter + 1) / (pg.sum() + tg.sum() + 1)
    return ce + dice_weight * dice


@torch.no_grad()
def predict_probs(model: torch.nn.Module, x: np.ndarray, device, win: int = 512, overlap: int = 128, bs: int = 8) -> np.ndarray:
    """Class probabilities (3, H, W) for a full image via overlapping windows,
    blended with a separable cosine (Hann-like) weight."""
    C, H, W = x.shape
    step = win - overlap
    rows = list(range(0, max(H - win, 0) + 1, step))
    cols = list(range(0, max(W - win, 0) + 1, step))
    if rows[-1] + win < H:
        rows.append(H - win)
    if cols[-1] + win < W:
        cols.append(W - win)
    w1 = np.sin(np.linspace(0, np.pi, win + 2)[1:-1]) ** 2 + 1e-3
    wgt = np.outer(w1, w1).astype(np.float32)
    acc = np.zeros((3, H, W), np.float32)
    norm = np.zeros((H, W), np.float32)
    coords = [(r, c) for r in rows for c in cols]
    model.eval()
    for i in range(0, len(coords), bs):
        batch = coords[i : i + bs]
        xb = torch.from_numpy(np.stack([x[:, r : r + win, c : c + win] for r, c in batch])).to(device)
        with torch.autocast(xb.device.type, dtype=torch.bfloat16, enabled=xb.device.type != "cpu"):
            pb = model(xb).float().softmax(1).cpu().numpy()
        for (r, c), p in zip(batch, pb):
            acc[:, r : r + win, c : c + win] += p * wgt
            norm[r : r + win, c : c + win] += wgt
    return acc / norm


class Confusion:
    """Pixel counts for the binary glacier class (ice ∪ debris) and debris."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0
        self.d_tp = self.d_fp = self.d_fn = 0

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        v = target != IGNORE
        pg, tg = (pred >= 1)[v], (target >= 1)[v] & (target != IGNORE)[v]
        self.tp += int((pg & tg).sum()); self.fp += int((pg & ~tg).sum())
        self.fn += int((~pg & tg).sum()); self.tn += int((~pg & ~tg).sum())
        pd_, td = (pred == 2)[v], (target == 2)[v]
        self.d_tp += int((pd_ & td).sum()); self.d_fp += int((pd_ & ~td).sum()); self.d_fn += int((~pd_ & td).sum())

    def summary(self) -> dict[str, float]:
        e = 1e-9
        return {
            "iou": self.tp / (self.tp + self.fp + self.fn + e),
            "precision": self.tp / (self.tp + self.fp + e),
            "recall": self.tp / (self.tp + self.fn + e),
            "f1": 2 * self.tp / (2 * self.tp + self.fp + self.fn + e),
            "debris_iou": self.d_tp / (self.d_tp + self.d_fp + self.d_fn + e),
        }
