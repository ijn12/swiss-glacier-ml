"""PyTorch datasets over the tile store.

Input channels (selected by `channels`):
  gray   luminance of RGB (ITU-R BT.601), scaled to [0, 1]
  rgb    three channels, [0, 1]
  elev   (z - 2800) / 800, from swissALTI3D (bilinear 2 m -> 1 m)
  slope  degrees / 90

Targets: 0 background, 1 ice, 2 debris-covered ice, 255 ignore (invalid).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import rasterio
import torch
from scipy.ndimage import gaussian_filter, zoom
from torch.utils.data import Dataset

from .dataset import DEM_RES, RES, TILE_DIR

IGNORE = 255


def channel_count(channels: tuple[str, ...]) -> int:
    return sum(3 if c == "rgb" else 1 for c in channels)


CACHE_DIR = TILE_DIR.parent / "cache"


def slope_deg(dem: np.ndarray, res: float = RES) -> np.ndarray:
    gy, gx = np.gradient(dem, res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def read_tile(tile_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode a tile from GeoTIFF: (rgb uint8 3xHxW, target uint8 HxW, dem float32 HxW at 1 m)."""
    with rasterio.open(TILE_DIR / f"{tile_id}.tif") as ds:
        a = ds.read()
    with rasterio.open(TILE_DIR / f"{tile_id}_dem.tif") as ds:
        dem2 = ds.read(1)
    target = a[3].copy()
    target[a[4] == 0] = IGNORE
    fill = float(np.nanmean(dem2)) if np.isfinite(dem2).any() else 0.0
    dem = zoom(np.nan_to_num(dem2, nan=fill), DEM_RES / RES, order=1)
    return a[:3], target, dem[: a.shape[1], : a.shape[2]].astype(np.float32)


def cache_tile(tile_id: str) -> None:
    """Write uncompressed arrays for memory-mapped access:
    rgb uint8 (3,H,W), target uint8 (H,W), elev float16 normalised, slope float16 normalised."""
    d = CACHE_DIR / tile_id
    if (d / "slope.npy").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    rgb, tgt, dem = read_tile(tile_id)
    np.save(d / "rgb.npy", rgb)
    np.save(d / "target.npy", tgt)
    np.save(d / "elev.npy", ((dem - 2800.0) / 800.0).astype(np.float16))
    np.save(d / "slope.npy", (slope_deg(dem) / 90.0).astype(np.float16))


@lru_cache(maxsize=1024)
def load_tile(tile_id: str) -> dict[str, np.ndarray]:
    """Memory-mapped arrays of a cached tile (keys: rgb, target, elev, slope)."""
    d = CACHE_DIR / tile_id
    return {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("rgb", "target", "elev", "slope")}


def make_input(tile: dict[str, np.ndarray], channels: tuple[str, ...], win: tuple[slice, slice] = (slice(None), slice(None))) -> np.ndarray:
    out = []
    rgb = np.asarray(tile["rgb"][:, win[0], win[1]], dtype=np.float32) / 255.0
    for c in channels:
        if c == "gray":
            out.append(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])
        elif c == "rgb":
            out.extend(rgb)
        elif c in ("elev", "slope"):
            out.append(np.asarray(tile[c][win], dtype=np.float32))
        else:
            raise ValueError(c)
    return np.stack(out).astype(np.float32)


def photometric_augment(img: np.ndarray, rng: np.random.Generator, n_img: int) -> np.ndarray:
    """Augment image channels only (first n_img). Targets the RGB-to-film shift:
    contrast/gamma changes, blur, grain."""
    x = img[:n_img]
    if rng.random() < 0.8:
        g = rng.uniform(0.6, 1.6)
        x = np.clip(x, 0, 1) ** g
    if rng.random() < 0.8:
        c, b = rng.uniform(0.6, 1.4), rng.uniform(-0.15, 0.15)
        x = (x - x.mean()) * c + x.mean() + b
    if rng.random() < 0.3:
        s = rng.uniform(0.5, 1.5)
        x = np.stack([gaussian_filter(ch, s) for ch in x])
    if rng.random() < 0.5:
        x = x + rng.normal(0, rng.uniform(0.005, 0.04), x.shape).astype(np.float32)
    img[:n_img] = np.clip(x, 0, 1)
    return img


class TileCrops(Dataset):
    """Random crops from tiles (training)."""

    def __init__(self, index: pd.DataFrame, channels=("gray", "elev", "slope"), crop: int = 512,
                 samples_per_tile: int = 8, augment: bool = True, seed: int = 0):
        self.ids = index.tile_id.tolist()
        self.channels, self.crop, self.spt, self.augment = tuple(channels), crop, samples_per_tile, augment
        self.n_img = sum(3 if c == "rgb" else 1 for c in self.channels if c in ("gray", "rgb"))
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.ids) * self.spt

    def __getitem__(self, i: int):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        tile = load_tile(self.ids[i // self.spt])
        tgt = tile["target"]
        H, W = tgt.shape
        for _ in range(10):  # prefer crops with mostly valid pixels
            r, c = rng.integers(0, H - self.crop + 1), rng.integers(0, W - self.crop + 1)
            t = tgt[r : r + self.crop, c : c + self.crop]
            if (t != IGNORE).mean() > 0.5:
                break
        x = make_input(tile, self.channels, (slice(r, r + self.crop), slice(c, c + self.crop)))
        t = t.copy()
        if self.augment:
            k = int(rng.integers(4))
            x, t = np.rot90(x, k, (1, 2)), np.rot90(t, k)
            if rng.random() < 0.5:
                x, t = x[:, :, ::-1], t[:, ::-1]
            x = photometric_augment(np.ascontiguousarray(x), rng, self.n_img)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(t)).long()
