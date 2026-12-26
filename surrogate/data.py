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

from msyn.layout import corner_contacts, feed_metal, port_gap_lw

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
    rects: np.ndarray            # (n, 12, 4) float32 cuts as cx, cy, w, h in mm, zero-padded (option D)

    def __len__(self):
        return len(self.name)

    def subset(self, idx):
        return Split(self.name[idx], self.mask[idx], self.y[idx], self.f,
                     {k: v[idx] for k, v in self.meta.items()}, self.rects[idx])

    def concat(self, other: "Split") -> "Split":
        """Both sets' layouts together (same frequencies; meta keys present in both)."""
        assert np.allclose(self.f, other.f)
        keys = self.meta.keys() & other.meta.keys()
        return Split(np.concatenate([self.name, other.name]), np.concatenate([self.mask, other.mask]),
                     np.concatenate([self.y, other.y]), self.f,
                     {k: np.concatenate([self.meta[k], other.meta[k]]) for k in keys},
                     np.concatenate([self.rects, other.rects]))


def load(path: str, drop_bad: bool = True) -> Split:
    """Read a packed set; by default drop runs that are not passive or hit the step cap."""
    with h5py.File(path, "r") as h:
        f_all = h["S"].attrs["f_hz"]
        band = np.flatnonzero((f_all >= F_BAND[0] - 1) & (f_all <= F_BAND[1] + 1))[::F_STEP]
        S = h["S"][:, band, :]                                   # (n, F, 2) complex64
        mask = np.unpackbits(h["mask"][:], axis=1)[:, :N * N].reshape(-1, N, N)
        meta = {k: h["meta"][k][:] for k in h["meta"]}
        meta["n_rects"] = h["n_rects"][:]
        if "port_gap_lw" not in meta:                            # sets packed before 23 Dec 2026
            meta["port_gap_lw"] = np.array([port_gap_lw(m) for m in mask])
            meta["corner_joined"] = np.array([corner_contacts(m)[1] for m in mask])
        for k in ("class",):
            meta[k] = meta[k].astype(str)
        name = h["name"][:].astype(str)
        rects = h["rects"][:].astype(np.float32)
    y = np.stack([S[..., 0].real, S[..., 0].imag, S[..., 1].real, S[..., 1].imag], axis=1)
    out = Split(name, mask, y.astype(np.float32), f_all[band], meta, rects)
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


CLASSES = ("connected", "coupled", "isolated")
N_CONN = len(CLASSES) + 1


def conn_features(split: Split, gap_lw: bool = False) -> np.ndarray:
    """(n, N_CONN) connectivity inputs: one-hot class, then the narrowest port-to-port gap in mm
    (0 if connected, 2 if isolated: no gap up to 1 mm joins the feeds). With gap_lw, one more:
    log2(1 + length / width of the gap) / 4 (0 if connected). Both flips keep them."""
    onehot = np.stack([split.meta["class"] == c for c in CLASSES], axis=1)
    assert onehot.any(1).all(), "unknown connectivity class"
    gap = np.nan_to_num(split.meta["port_gap_mm"], nan=2.0)
    cols = [onehot, gap[:, None]]
    if gap_lw:
        cols.append(np.log2(1 + split.meta["port_gap_lw"])[:, None] / 4)
    return np.concatenate(cols, axis=1).astype(np.float32)


class Batcher:
    """Holds a split on the device and yields augmented batches. With conn, the layout's
    connectivity features are added as N_CONN constant input channels. With feed_map, two more
    channels mark the metal joined to port 1 and to port 2; a left-right flip swaps them. With
    phys (groups of surrogate.physics: geo, width, gap), the physics-informed maps follow. With
    cavity = (effective permittivity, Q), the cavity-model |S21| curve (F + 1 values, surrogate.physics.cavity_s21) is packed into
    one last channel, after the flips: both flips leave it unchanged. CNNA(n_extra=F + 1) unpacks it.
    port_cavity (a name in surrogate.physics.PORT_MODELS) appends the curve of port_s21 (F + 1 more values) in the same way,
    port_poles = K after it the 4 K + 1 raw numbers of the K pole pairs fitted to that curve, and port_modes
    last the modes themselves (lam, a1, a2 each); a left-right flip swaps a1 and a2."""

    def __init__(self, split: Split, device, p_yflip: float = 0.0, p_xflip: float = 0.0, conn: bool = False,
                 feed_map: bool = False, phys: tuple[str, ...] = (), cavity: list[tuple[float, float]] | None = None,
                 gap_lw: bool = False, port_cavity: str | None = None, port_poles: int = 0,
                 port_modes: bool = False):
        self.conn = torch.as_tensor(conn_features(split, gap_lw), device=device) if conn else None
        maps = split.mask[:, None]                                          # (n, 1, 120, 120) and more
        swaps = []
        if feed_map:
            maps = np.concatenate([maps, np.stack([feed_metal(m) for m in split.mask])], axis=1)
            swaps.append((1, 2))
        if phys:
            from surrogate import physics as P                              # needs scipy
            swaps += P.channel_swaps(phys, maps.shape[1])
            maps = np.concatenate([maps, np.stack([P.phys_maps(m, phys) for m in split.mask])], axis=1)
        self.maps = torch.as_tensor(maps, dtype=torch.float32, device=device)
        self.cavity = self.cavity_flip = None
        if cavity or port_cavity:
            from surrogate import physics as P
            curves = [P.cavity_features(split.mask, split.f, *c) for c in cavity or ()]
            if port_cavity:
                curves.append(P.port_features(split.mask, split.f, port_cavity))
            if port_poles:
                curves.append(P.port_poles(split.mask, split.f, port_cavity, port_poles))
            if port_modes:
                curves.append(P.port_mode_table(split.mask, split.f, port_cavity))
            self.cavity = torch.as_tensor(np.concatenate(curves, axis=1), device=device)
            if port_modes:
                order = np.arange(self.cavity.shape[1])
                n = curves[-1].shape[1]
                order[-n:] = order[-n:].reshape(-1, 3)[:, [0, 2, 1]].ravel()
                self.cavity_flip = torch.as_tensor(order, device=device)
        self.xflip_order = list(range(maps.shape[1]))
        for a, b in swaps:
            self.xflip_order[a], self.xflip_order[b] = b, a
        self.y = torch.as_tensor(split.y, device=device)
        self.fixed = torch.as_tensor(fixed_channels(), device=device)
        self.p_yflip, self.p_xflip = p_yflip, p_xflip
        self.device = device

    def __len__(self):
        return len(self.y)

    def inputs(self, maps: torch.Tensor, idx: torch.Tensor, xflip: torch.Tensor | None = None) -> torch.Tensor:
        parts = [maps, self.fixed.expand(len(maps), -1, -1, -1)]
        if self.conn is not None:
            parts.append(self.conn[idx][:, :, None, None].expand(-1, -1, N, N))
        if self.cavity is not None:
            packed = torch.zeros(len(maps), N * N, device=maps.device)
            given = self.cavity[idx]
            if self.cavity_flip is not None and xflip is not None:
                given = torch.where(xflip[:, None], given[:, self.cavity_flip], given)
            packed[:, :self.cavity.shape[1]] = given
            parts.append(packed.view(-1, 1, N, N))
        return torch.cat(parts, dim=1)

    def batches(self, batch_size: int, shuffle: bool, gen: torch.Generator | None = None):
        n = len(self.y)
        order = torch.randperm(n, generator=gen, device="cpu") if shuffle else torch.arange(n)
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size].to(self.device)
            m, y = self.maps[idx], self.y[idx]
            w11, xflip = torch.ones(len(idx), device=self.device), None
            if self.p_yflip > 0:
                flip = torch.rand(len(idx), generator=gen).to(self.device) < self.p_yflip
                m = torch.where(flip[:, None, None, None], m.flip(2), m)    # rows are y
            if self.p_xflip > 0:
                flip = xflip = torch.rand(len(idx), generator=gen).to(self.device) < self.p_xflip
                m = torch.where(flip[:, None, None, None], m.flip(3)[:, self.xflip_order], m)   # columns are x
                w11 = torch.where(flip, torch.zeros_like(w11), w11)        # S11 is now S22: unknown
            yield self.inputs(m, idx, xflip), y, w11


# ---- option D: the cut list as a set of tokens ----

HALF = 15.0                      # half the design area, mm
FEED_W = 1.0                     # feed width, mm
N_TOKEN_FEATURES = 11


def rect_tokens(rects: torch.Tensor, n_rects: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cuts (n, R, 4: cx, cy, w, h in mm) to tokens (n, R + 2, F) and a padding mask (n, R + 2).

    Tokens 0 and 1 are the feeds at the left and right edges (x = -15 and +15 mm, 1 mm wide, zero
    length); the rest are the cuts, clipped to the area. Features: the four edges and the centre
    over 15 mm, the size over 30 mm, log size, and a cut/feed flag. True in the mask = padding.
    """
    n, R, _ = rects.shape
    feeds = torch.tensor([[-HALF, 0.0, 0.0, FEED_W], [HALF, 0.0, 0.0, FEED_W]], device=rects.device)
    r = torch.cat([feeds.expand(n, -1, -1), rects], dim=1)                   # (n, R + 2, 4)
    x0 = (r[..., 0] - r[..., 2] / 2).clamp(-HALF, HALF)
    x1 = (r[..., 0] + r[..., 2] / 2).clamp(-HALF, HALF)
    y0 = (r[..., 1] - r[..., 3] / 2).clamp(-HALF, HALF)
    y1 = (r[..., 1] + r[..., 3] / 2).clamp(-HALF, HALF)
    w, h = x1 - x0, y1 - y0
    logs = lambda v: torch.log(v.clamp(min=0.05) / 0.25) / torch.log(torch.tensor(120.0))
    is_cut = torch.ones_like(x0)
    is_cut[:, :2] = 0
    tok = torch.stack([x0 / HALF, x1 / HALF, y0 / HALF, y1 / HALF, (x0 + x1) / (2 * HALF),
                       (y0 + y1) / (2 * HALF), w / (2 * HALF), h / (2 * HALF), logs(w), logs(h), is_cut], dim=-1)
    pad = torch.arange(R + 2, device=rects.device)[None, :] >= (n_rects[:, None] + 2)
    return tok * (~pad)[..., None], pad


class RectBatcher:
    """Like Batcher, but yields the cut list as tokens: x = (tokens, padding mask).

    The flips are sign changes: top-bottom cy -> -cy (a full sample); left-right cx -> -cx
    (S11 becomes S22, so its loss weight is 0). The feed tokens are symmetric and stay.
    With conn, every token also carries the layout's N_CONN connectivity features.
    """

    def __init__(self, split: Split, device, p_yflip: float = 0.0, p_xflip: float = 0.0, conn: bool = False):
        self.conn = torch.as_tensor(conn_features(split), device=device) if conn else None
        self.rects = torch.as_tensor(split.rects, device=device)
        self.n_rects = torch.as_tensor(split.meta["n_rects"].astype(np.int64), device=device)
        self.y = torch.as_tensor(split.y, device=device)
        self.p_yflip, self.p_xflip = p_yflip, p_xflip
        self.device = device

    def __len__(self):
        return len(self.y)

    def batches(self, batch_size: int, shuffle: bool, gen: torch.Generator | None = None):
        n = len(self.y)
        order = torch.randperm(n, generator=gen, device="cpu") if shuffle else torch.arange(n)
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size].to(self.device)
            r, y = self.rects[idx].clone(), self.y[idx]
            w11 = torch.ones(len(idx), device=self.device)
            if self.p_yflip > 0:
                flip = torch.rand(len(idx), generator=gen).to(self.device) < self.p_yflip
                r[..., 1] = torch.where(flip[:, None], -r[..., 1], r[..., 1])
            if self.p_xflip > 0:
                flip = torch.rand(len(idx), generator=gen).to(self.device) < self.p_xflip
                r[..., 0] = torch.where(flip[:, None], -r[..., 0], r[..., 0])
                w11 = torch.where(flip, torch.zeros_like(w11), w11)
            tok, pad = rect_tokens(r, self.n_rects[idx])
            if self.conn is not None:
                c = self.conn[idx][:, None].expand(-1, tok.shape[1], -1)
                tok = torch.cat([tok, c * (~pad)[..., None]], dim=-1)
            yield (tok, pad), y, w11
