"""Physics-informed input maps computed from the metal mask (PyTorch venv: needs scipy).

The CNN has to infer lengths and widths from the raw mask with local filters. These
maps hand it the quantities that set S21 directly, in mm / SCALE_MM:

  geo   (2 maps + 1 constant): shortest path through the metal from feed 1 and from
        feed 2 (0 where the feed's metal does not reach), and the port-to-port path
        length (0 when the feeds are not joined). Resonances are set by electrical
        lengths; the guided wavelength at 3 GHz is about 60 mm, so a half-wave
        resonator is about 30 mm long.
  width (2 maps): length of the metal run through each metal pixel along x and along
        y (strip widths and lengths set line impedance and stub lengths).
  gap   (2 maps): the same for the empty pixels (gap widths set coupling; a slot is a
        run long one way and short the other).

Paths move between 4-connected metal pixels, diagonally only when both side pixels are
metal, so what a feed reaches is exactly the metal msyn.layout.feed_metal marks.

Flips: run lengths do not change under either flip. The path maps flip with the mask
(the feeds sit symmetrically about the centre rows), and a left-right flip swaps the
two path maps; the port-to-port length is unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

N = 120
PIXEL_MM = 0.25
SCALE_MM = 30.0                   # about half the guided wavelength at 3 GHz
FEED_ROWS = slice(N // 2 - 2, N // 2 + 2)   # the 1 mm feed, as msyn.layout.feed_metal

GROUPS = {"geo": 3, "width": 2, "gap": 2}   # channels per group
# channel pairs that swap under a left-right flip, as offsets within the group
SWAPS = {"geo": (0, 1)}


def _edges(mask: np.ndarray):
    """Graph of metal pixels: 4-neighbours (length 1) and diagonals without corner cutting (sqrt 2)."""
    m = mask.astype(bool)
    idx = np.arange(N * N).reshape(N, N)
    rows, cols, w = [], [], []
    for dy, dx, length in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))):
        a = m[:N - dy, max(0, -dx):N - max(0, dx)]
        b = m[dy:, max(0, dx):N + min(0, dx)]
        ok = a & b
        if dy and dx:                          # both side pixels must be metal
            ok &= m[:N - dy, max(0, dx):N + min(0, dx)] & m[dy:, max(0, -dx):N - max(0, dx)]
        ia = idx[:N - dy, max(0, -dx):N - max(0, dx)][ok]
        ib = idx[dy:, max(0, dx):N + min(0, dx)][ok]
        rows += [ia, ib]
        cols += [ib, ia]
        w += [np.full(len(ia), length)] * 2
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(w)


def feed_paths(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Shortest path length in mm through the metal from each feed's edge pixels to every
    pixel (inf where unreached), and the port-to-port length (inf if the feeds are not joined)."""
    r, c, w = _edges(mask)
    src = N * N                                # virtual source node, 0-length edges to a feed's pixels
    out = []
    feed_px = []
    for col in (0, N - 1):
        px = np.arange(N)[FEED_ROWS] * N + col
        px = px[mask.reshape(-1)[px] > 0]
        feed_px.append(px)
        g = coo_matrix((np.concatenate([w, np.full(len(px), 1e-9)]),
                        (np.concatenate([r, np.full(len(px), src)]), np.concatenate([c, px]))),
                       shape=(N * N + 1, N * N + 1)).tocsr()
        d = dijkstra(g, indices=src)[:N * N]
        out.append(d.reshape(N, N) * PIXEL_MM)
    # feed 2's edge pixels as reached from feed 1, plus half a pixel at each end
    p2p = min((out[0].reshape(-1)[feed_px[1]].min() if len(feed_px[1]) else np.inf), np.inf)
    return out[0], out[1], (p2p + PIXEL_MM) if np.isfinite(p2p) else np.inf


def run_lengths(mask: np.ndarray, value: int) -> tuple[np.ndarray, np.ndarray]:
    """For every pixel equal to value: length in mm of its run of such pixels along x and along y
    (0 elsewhere)."""
    m = (mask == value)

    def along_rows(a):
        out = np.zeros(a.shape, np.float32)
        for i, row in enumerate(a):
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                out[i, s:e] = e - s
        return out

    return along_rows(m) * PIXEL_MM, along_rows(m.T).T * PIXEL_MM


def phys_maps(mask: np.ndarray, groups: tuple[str, ...]) -> np.ndarray:
    """(C, N, N) float32 maps of the chosen groups, in the order of GROUPS, scaled by SCALE_MM."""
    parts = []
    if "geo" in groups:
        d1, d2, p2p = feed_paths(mask)
        parts += [np.where(np.isfinite(d1), d1, 0), np.where(np.isfinite(d2), d2, 0),
                  np.full((N, N), p2p if np.isfinite(p2p) else 0)]
    if "width" in groups:
        parts += list(run_lengths(mask, 1))
    if "gap" in groups:
        parts += list(run_lengths(mask, 0))
    return (np.stack(parts) / SCALE_MM).astype(np.float32)


def channel_swaps(groups: tuple[str, ...], offset: int) -> list[tuple[int, int]]:
    """Absolute channel pairs (starting at offset) that a left-right flip swaps."""
    pairs, at = [], offset
    for g in GROUPS:
        if g in groups:
            if g in SWAPS:
                a, b = SWAPS[g]
                pairs.append((at + a, at + b))
            at += GROUPS[g]
    return pairs


# ---- cavity model: resonances of the metal shape ----

C0 = 2.998e8
EPS_EFF = 3.5                      # effective permittivity of a wide strip on RO4835 (eps_r 3.739, h 0.508 mm)
CAVITY_Q = 30.0                    # loaded Q of every mode (a rough, fixed guess)
CAVITY_K = 20                      # modes solved for; the 20th lies far above 4 GHz on these shapes
CAVITY_FLOOR_DB = -60.0


def cavity_modes(mask: np.ndarray, k: int = CAVITY_K):
    """Cavity model of the metal as a microstrip resonator: eigenmodes of the 2-D Helmholtz equation
    on the metal pixels with open (magnetic-wall) edges, i.e. the Neumann graph Laplacian. Returns the
    mode frequencies (Hz) and each mode's summed amplitude at the feed-1 and feed-2 edge pixels."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    m = mask.astype(bool)
    idx = -np.ones((N, N), int)
    idx[m] = np.arange(m.sum())
    r, c = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = m[:N - dy, :N - dx] & m[dy:, dx:]
        r.append(idx[:N - dy, :N - dx][a])
        c.append(idx[dy:, dx:][a])
    r, c, n = np.concatenate(r), np.concatenate(c), int(m.sum())
    if n < 4:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    A = coo_matrix((np.ones(2 * len(r)), (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
    L = diags(np.asarray(A.sum(1)).ravel()) - A
    lam, vec = eigsh(L, k=min(k, n - 2), sigma=-1e-3, which="LM")
    fm = C0 / (2 * np.pi * np.sqrt(EPS_EFF)) * np.sqrt(np.maximum(lam, 0)) / (PIXEL_MM * 1e-3)
    rows = np.arange(N)[FEED_ROWS]
    p1, p2 = idx[rows, 0], idx[rows, N - 1]
    a1 = vec[p1[p1 >= 0]].sum(0) if (p1 >= 0).any() else np.zeros(len(lam))
    a2 = vec[p2[p2 >= 0]].sum(0) if (p2 >= 0).any() else np.zeros(len(lam))
    return fm, a1, a2


def cavity_s21(mask: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
    """(F + 1,) float32: the cavity model's |S21| shape in dB relative to its peak in the band, floored at
    CAVITY_FLOOR_DB, over 40; then log10 of the peak + 20 (connected layouts: about -1 to 0). All zero when
    the feeds share no mode (not joined by metal): the cavity model has no coupling to offer there."""
    fm, a1, a2 = cavity_modes(mask)
    w = f_hz[:, None]
    z = np.abs(((a1 * a2)[None] / (fm[None] ** 2 - w ** 2 + 1j * w * fm[None] / CAVITY_Q)).sum(1)) if len(fm) else 0 * f_hz
    peak = z.max()
    if not peak > 1e-25:                       # feeds on different metal: only numerical noise
        return np.zeros(len(f_hz) + 1, np.float32)
    db = np.maximum(20 * np.log10(z / peak + 1e-12), CAVITY_FLOOR_DB)
    return np.append(db / 40, np.log10(peak) + 20).astype(np.float32)          # peak about 1e-21 to 1e-20 / Hz^2


def cavity_features(masks: np.ndarray, f_hz: np.ndarray, cache_dir: str | None = "data/cache") -> np.ndarray:
    """(n, F + 1) cavity_s21 of every mask, cached on disk by a hash of the masks, f and settings."""
    import hashlib
    from pathlib import Path
    key = hashlib.sha1(np.ascontiguousarray(masks).tobytes() + np.asarray(f_hz, np.float64).tobytes()
                       + repr((EPS_EFF, CAVITY_Q, CAVITY_K, CAVITY_FLOOR_DB)).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"cavity_{key}.npy" if cache_dir else None
    if path is not None and path.exists():
        return np.load(path)
    out = np.stack([cavity_s21(m, f_hz) for m in masks])
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, out)
    return out
