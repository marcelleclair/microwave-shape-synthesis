"""Load packed HDF5 sets and build the network inputs and targets.

Targets are Re and Im of S11 and S21 on 101 points from 2 to 4 GHz (every second
point of the 10 MHz post-processing grid), stacked as (4, 101): Re S11, Im S11,
Re S21, Im S21.

Inputs are 3 x 120 x 120: the metal mask, a port map (1 on the feed-end pixels at
the left and right edges) and x normalised to -1..1. The last two are fixed: a
convolution is translation-invariant and the physics is not.

Flips (applied to the mask only; the fixed channels stay):
  * top-bottom: S11 and S21 unchanged, so the flipped copy is a full sample;
  * left-right: the ports swap, so S11 becomes the unknown S22 while S21 stays
    (reciprocity). The flipped copy trains S21 only: its S11 weight is 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np
import torch

N = 120
F_BAND = (2e9, 4e9)
F_STEP = 2                       # every second 10 MHz point: 101 points
PORT_ROWS = slice(N // 2 - 2, N // 2 + 2)   # the 1 mm feed: 4 pixels about the centre


@dataclass
class Split:
    name: np.ndarray             # (n,) layout names
    mask: np.ndarray             # (n, 120, 120) uint8
    y: np.ndarray                # (n, 4, F) float32
    f: np.ndarray                # (F,) Hz
    meta: dict                   # 1-D arrays: class, metal_fraction, n_rects, passive, capped, ...

    def __len__(self):
        return len(self.name)

    def subset(self, idx):
        return Split(self.name[idx], self.mask[idx], self.y[idx], self.f,
                     {k: v[idx] for k, v in self.meta.items()})


def load(path: str, drop_bad: bool = True) -> Split:
    """Read a packed set; by default drop runs that are not passive or hit the step cap."""
    with h5py.File(path, "r") as h:
        f_all = h["S"].attrs["f_hz"]
        band = np.flatnonzero((f_all >= F_BAND[0] - 1) & (f_all <= F_BAND[1] + 1))[::F_STEP]
        S = h["S"][:, band, :]                                   # (n, F, 2) complex64
        mask = np.unpackbits(h["mask"][:], axis=1)[:, :N * N].reshape(-1, N, N)
        meta = {k: h["meta"][k][:] for k in h["meta"]}
        meta["n_rects"] = h["n_rects"][:]
        for k in ("class",):
            meta[k] = meta[k].astype(str)
        name = h["name"][:].astype(str)
    y = np.stack([S[..., 0].real, S[..., 0].imag, S[..., 1].real, S[..., 1].imag], axis=1)
    out = Split(name, mask, y.astype(np.float32), f_all[band], meta)
    if drop_bad:
        keep = meta["passive"] & ~meta["capped"]
        out = out.subset(np.flatnonzero(keep))
    return out


def split_by_layout(n: int, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random train/val indices by layout. Flipped copies are made on the fly from the
    training layouts, so a layout and its mirror images never straddle the split."""
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(round(n * val_frac))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def fixed_channels() -> np.ndarray:
    port = np.zeros((N, N), np.float32)
    port[PORT_ROWS, 0] = 1
    port[PORT_ROWS, -1] = 1
    x = np.broadcast_to(np.linspace(-1, 1, N, dtype=np.float32), (N, N))
    return np.stack([port, x])


class Batcher:
    """Holds a split on the device and yields augmented batches."""

    def __init__(self, split: Split, device, p_yflip: float = 0.0, p_xflip: float = 0.0):
        self.mask = torch.as_tensor(split.mask, dtype=torch.float32, device=device)
        self.y = torch.as_tensor(split.y, device=device)
        self.fixed = torch.as_tensor(fixed_channels(), device=device)
        self.p_yflip, self.p_xflip = p_yflip, p_xflip
        self.device = device

    def __len__(self):
        return len(self.y)

    def inputs(self, mask: torch.Tensor) -> torch.Tensor:
        return torch.cat([mask[:, None], self.fixed.expand(len(mask), -1, -1, -1)], dim=1)

    def batches(self, batch_size: int, shuffle: bool, gen: torch.Generator | None = None):
        n = len(self.y)
        order = torch.randperm(n, generator=gen, device="cpu") if shuffle else torch.arange(n)
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size].to(self.device)
            m, y = self.mask[idx], self.y[idx]
            w11 = torch.ones(len(idx), device=self.device)
            if self.p_yflip > 0:
                flip = torch.rand(len(idx), generator=gen).to(self.device) < self.p_yflip
                m = torch.where(flip[:, None, None], m.flip(1), m)          # rows are y
            if self.p_xflip > 0:
                flip = torch.rand(len(idx), generator=gen).to(self.device) < self.p_xflip
                m = torch.where(flip[:, None, None], m.flip(2), m)          # columns are x
                w11 = torch.where(flip, torch.zeros_like(w11), w11)        # S11 is now S22: unknown
            yield self.inputs(m), y, w11
