"""Feng et al.'s pole-residue neuro-TF model with pole-residue tracking, for fixed-cut-count sets.

After F. Feng, C. Zhang, J. Ma and Q.-J. Zhang, "Parametric modeling of EM behavior of microwave
components using combined neural networks and pole-residue-based transfer functions", IEEE TMTT
64(1), 2016. Their method needs a fixed vector of smooth geometric parameters, so it only applies
to sets where every layout has the same number of cuts (layouts/two_cut: 2 cuts, 8 numbers).

  1. Each training layout's S21 is vector-fitted with the fewest pole pairs that reach a tolerance
     (poles.fit_min_order), usually on Feng's shifted axis (fscale 0.3: 2 to 4 GHz -> 0.9 to 1.1).
  2. Tracking (track): layouts of the lowest order are raised one pole at a time until every layout
     has the maximum order. One pole is split into two equal poles with half the residue each, so
     the response does not change. The pole to split is the one whose split puts the sorted pole
     frequencies closest to those of the nearest layout (in parameter space) that has one more
     pole. Layouts are raised in order of their summed distance to the higher-order layouts (Feng
     2017, eq. 18). The 2017 paper breaks near-ties with adjoint sensitivities; openEMS has none.
  3. FengNet: one MLP for the poles, one for the residues and constant (Feng's separate networks),
     trained first on the tracked poles and residues, then on S21 itself.

Parameters: for each cut its four edges clipped to the design area, over 15 mm (8 numbers for two
cuts). The cuts are sorted by centre x then y; distances take the cheapest cut order and flip, as
both flips keep S21 (top-bottom: the same two-port; left-right: S21 = S12).
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
from torch import nn

from surrogate import poles as PR

HALF = 15.0


def edges(rects: np.ndarray) -> np.ndarray:
    """Cuts (..., R, 4: cx, cy, w, h in mm) to clipped edges (..., R, 4: x0, x1, y0, y1) over 15 mm."""
    cx, cy, w, h = np.moveaxis(rects, -1, 0)
    e = np.stack([cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2], axis=-1)
    return np.clip(e, -HALF, HALF) / HALF


def flip(rects: np.ndarray, fx: bool, fy: bool) -> np.ndarray:
    r = rects.copy()
    if fx:
        r[..., 0] = -r[..., 0]
    if fy:
        r[..., 1] = -r[..., 1]
    return r


def features(rects: np.ndarray) -> np.ndarray:
    """Cuts (n, R, 4) to the parameter vector (n, 4 R): clipped edges, cuts sorted by centre x then y."""
    e = edges(rects)
    key = (e[..., 0] + e[..., 1]) * 1e3 + (e[..., 2] + e[..., 3])
    order = np.argsort(key, axis=1, kind="stable")
    return np.take_along_axis(e, order[..., None], axis=1).reshape(len(rects), -1)


def variants(rects: np.ndarray) -> np.ndarray:
    """Every cut order and flip of each layout as unsorted edge vectors (n, V, 4 R)."""
    n, R, _ = rects.shape
    out = []
    for fx, fy in itertools.product((False, True), repeat=2):
        e = edges(flip(rects, fx, fy))
        for perm in itertools.permutations(range(R)):
            out.append(e[:, list(perm)].reshape(n, -1))
    return np.stack(out, axis=1)


def distances(rects: np.ndarray, other: np.ndarray | None = None, scale: np.ndarray | None = None) -> np.ndarray:
    """Parameter distance (n, m) from each layout of rects to each of other (default: rects itself,
    with an infinite diagonal): L1 over features divided by scale (default: their SD over rects), at
    the cheapest cut order and flip. Feng 2016 eq. (6), with the SD in place of the DOE spacing."""
    canon = features(rects)
    var = variants(rects if other is None else other)
    scale = canon.std(0) + 1e-6 if scale is None else scale
    D = np.stack([(np.abs(var - c[None, None]) / scale).sum(-1).min(1) for c in canon])
    if other is None:
        D = np.minimum(D, D.T)
        np.fill_diagonal(D, np.inf)
    return D


def _split_cost(om: np.ndarray, m: int, om_l: np.ndarray) -> float:
    """Feng's sum of differences: split pole m of om (sorted), compare with the neighbour's om_l."""
    new = np.sort(np.insert(om, m, om[m]))
    if len(new) == len(om_l):
        return float(np.abs(new - om_l).sum())
    return float(np.abs(new[:, None] - om_l[None]).min(1).sum())     # neighbour has more poles


def track(fits: list[tuple[np.ndarray, np.ndarray]], D: np.ndarray, log=print):
    """Raise every fit to the highest order by pole splitting. fits: per layout (poles, residues),
    sorted by frequency, unscaled units. Returns the new list and the number of splits per layout."""
    fits = [(p.copy(), r.copy()) for p, r in fits]
    order = np.array([len(p) for p, _ in fits])
    n_max, splits = order.max(), np.zeros(len(fits), int)
    while order.min() < n_max:
        lo = order.min()
        group = np.flatnonzero(order == lo)
        higher = order > lo
        for k in group[np.argsort(D[np.ix_(group, np.flatnonzero(higher))].sum(1))]:
            cand = np.flatnonzero(order > lo)
            cand = cand[order[cand] == order[cand].min()]               # Feng: order lo + 1 when it exists
            L = cand[np.argmin(D[k, cand])]
            p, r = fits[k]
            om_l = np.sort(fits[L][0].imag)
            m = int(np.argmin([_split_cost(p.imag, j, om_l) for j in range(len(p))]))
            p, r = np.insert(p, m, p[m]), np.insert(r, m, r[m] / 2)
            r[m + 1] = r[m]
            o = np.argsort(p.imag, kind="stable")
            fits[k] = (p[o], r[o])
            order[k] += 1
            splits[k] += 1
        log(f"  tracking: order {lo} -> {lo + 1} for {len(group)} layouts")
    return fits, splits


def mlp(n_in: int, n_out: int, hidden: tuple[int, ...], act=nn.Tanh) -> nn.Sequential:
    layers, c = [], n_in
    for h in hidden:
        layers += [nn.Linear(c, h), act()]
        c = h
    return nn.Sequential(*layers, nn.Linear(c, n_out))


class FengNet(nn.Module):
    """Separate MLPs for the poles (omega, ln sigma: 2 K) and for the residues and constant
    (Re, Im of rho, d: 2 K + 1). raw() gives poles.py's 4 K + 1 layout; forward gives complex S21."""

    def __init__(self, n_in: int, K: int, f_hz: np.ndarray, x_mean, x_std, start: np.ndarray,
                 hidden=(64, 64), scale: float = 1.0):
        super().__init__()
        self.K, self.scale = K, scale
        self.poles, self.res = mlp(n_in, 2 * K, hidden), mlp(n_in, 2 * K + 1, hidden)
        self.register_buffer("f", torch.as_tensor(f_hz, dtype=torch.float32))
        self.register_buffer("mu", torch.as_tensor(x_mean, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(x_std, dtype=torch.float32))
        with torch.no_grad():                                                     # start at the median targets
            for net, part in ((self.poles, start[:2 * K]), (self.res, start[2 * K:])):
                net[-1].weight.mul_(0.1)
                net[-1].bias.copy_(torch.as_tensor(part, dtype=torch.float32))

    def raw(self, x):
        z = (x - self.mu) / self.sd
        return torch.cat([self.poles(z), self.res(z)], dim=1)

    def forward(self, x):
        return PR.decode(self.raw(x), self.f, self.scale)
