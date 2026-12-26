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
# EPS 3.5 and Q 30. Tuning the curve alone against openEMS (300 connected training layouts each of
# four_cut and pilot, no network) favoured EPS 3.4 and Q 10 (dB error 4.58 to 3.82 on four cuts), and a
# width-dependent (Hammerstad) permittivity did no better than a uniform one. But the network trained
# on the Q 10 curve was worse (connected val: four cuts 3.82 to 3.99 dB, three cuts 3.49 to 3.70):
# broader peaks locate resonances less precisely. The feeds are one-pixel stubs on each side
# (msyn.layout._with_feeds); runs before 20 Dec 2026 (c*_cav_s*, s21db_cav_s*) had none, and adding
# them gives four cuts 3.82 to 3.81, three cuts 3.49 to 3.32 (c*_cav3_s*).
EPS_EFF = 3.5                      # effective permittivity (RO4835: eps_r 3.739, h 0.508 mm)
CAVITY_Q = 30.0                    # loaded Q of every mode
GAP_ALPHA = 0.0                    # weight of the links across narrow gaps between different pieces of metal;
# a negative result, off by default: on coupled layouts (S21 about -37 dB, near the -40 dB floor) its
# curve matched openEMS worse than the median coupled spectrum at every alpha from 0.003 to 1, and it
# hurt connected layouts by linking floating metal
GAP_MAX_PX = 4                     # widest gap linked (1 mm, the coupled-class limit)
CAVITY_K = 20                      # modes solved for; the 20th lies far above 4 GHz on these shapes
CAVITY_FLOOR_DB = -60.0


def _gap_links(mask: np.ndarray, max_px: int):
    """Pairs of metal pixels facing each other straight across an empty run of at most max_px pixels
    along x or y, on different pieces of metal (4-connected); returns (pixel a, pixel b, gap px)."""
    from msyn.layout import label_islands
    labels, _ = label_islands(mask)
    out = []
    for lab in (labels, labels.T):
        for i, row in enumerate(lab):
            metal = np.flatnonzero(row > 0)
            if len(metal) < 2:
                continue
            g = np.diff(metal) - 1                                  # empty pixels between metal neighbours
            k = np.flatnonzero((g > 0) & (g <= max_px))
            a, b = metal[k], metal[k + 1]
            k2 = row[a] != row[b]
            for x0, x1, gg in zip(a[k2], b[k2], g[k][k2]):
                out.append(((i, x0), (i, x1), gg) if lab is labels else ((x0, i), (x1, i), gg))
    return out


def cavity_modes(mask: np.ndarray, k: int = CAVITY_K, eps: float = EPS_EFF, gap_alpha: float = GAP_ALPHA):
    """Cavity model of the metal as a microstrip resonator: eigenmodes of the 2-D Helmholtz equation
    on the metal pixels with open (magnetic-wall) edges, i.e. the Neumann graph Laplacian. The feed
    lines are included as a one-pixel stub outside each edge (as in msyn.layout's connectivity), and
    the modes' amplitudes are read there. With gap_alpha, metal pixels facing each other across a gap
    of at most GAP_MAX_PX between different pieces of metal (feeds included) are linked with weight
    gap_alpha / gap width (a crude series capacitance), so modes can span gap-coupled pieces. Returns
    the mode frequencies (Hz) and each mode's summed amplitude at feed 1 and at feed 2."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    from msyn.layout import _with_feeds
    pm = _with_feeds(mask.astype(np.uint8), 2)
    H, W = pm.shape
    m = pm.astype(bool)
    idx = -np.ones((H, W), int)
    idx[m] = np.arange(m.sum())
    r, c = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = m[:H - dy, :W - dx] & m[dy:, dx:]
        r.append(idx[:H - dy, :W - dx][a])
        c.append(idx[dy:, dx:][a])
    r, c, n = np.concatenate(r), np.concatenate(c), int(m.sum())
    w = np.ones(len(r))
    if gap_alpha > 0:
        links = _gap_links(pm, GAP_MAX_PX)
        if links:
            r = np.r_[r, [idx[p] for p, _, _ in links]]
            c = np.r_[c, [idx[q] for _, q, _ in links]]
            w = np.r_[w, [gap_alpha / g for _, _, g in links]]
    A = coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
    L = diags(np.asarray(A.sum(1)).ravel()) - A
    lam, vec = eigsh(L, k=min(k, n - 2), sigma=-1e-3, which="LM")
    fm = C0 / (2 * np.pi * np.sqrt(eps)) * np.sqrt(np.maximum(lam, 0)) / (PIXEL_MM * 1e-3)
    rows = np.arange(H)[FEED_ROWS]
    return fm, vec[idx[rows, 0]].sum(0), vec[idx[rows, W - 1]].sum(0)


def cavity_curve(fm, a1, a2, f_hz: np.ndarray, q: float = CAVITY_Q) -> np.ndarray:
    """|S21| of the cavity model up to a constant: sum over modes of a1 a2 / (fm^2 - f^2 + j f fm / Q)."""
    w = f_hz[:, None]
    if not len(fm):
        return 0 * f_hz
    return np.abs(((a1 * a2)[None] / (fm[None] ** 2 - w ** 2 + 1j * w * fm[None] / q)).sum(1))


def cavity_s21(mask: np.ndarray, f_hz: np.ndarray, eps: float = EPS_EFF, q: float = CAVITY_Q,
               gap_alpha: float = GAP_ALPHA) -> np.ndarray:
    """(F + 1,) float32: the cavity model's |S21| shape in dB relative to its peak in the band, floored at
    CAVITY_FLOOR_DB, over 40; then log10 of the peak + 20 (connected layouts: about -1 to 0). All zero when
    the feeds share no mode (not joined by metal, nor by a linked gap): no coupling to offer there."""
    z = cavity_curve(*cavity_modes(mask, eps=eps, gap_alpha=gap_alpha), f_hz, q)
    peak = z.max()
    if not peak > 1e-25:                       # feeds on unlinked metal: only numerical noise
        return np.zeros(len(f_hz) + 1, np.float32)
    db = np.maximum(20 * np.log10(z / peak + 1e-12), CAVITY_FLOOR_DB)
    return np.append(db / 40, np.log10(peak) + 20).astype(np.float32)          # peak about 1e-21 to 1e-20 / Hz^2


def cavity_features(masks: np.ndarray, f_hz: np.ndarray, eps: float = EPS_EFF, q: float = CAVITY_Q,
                     gap_alpha: float = GAP_ALPHA, cache_dir: str | None = "data/cache") -> np.ndarray:
    """(n, F + 1) cavity_s21 of every mask, cached layout by layout."""
    return _by_layout(masks, f_hz, "cavity", ('feeds', eps, q, CAVITY_K, CAVITY_FLOOR_DB, gap_alpha, GAP_MAX_PX),
                      lambda m: cavity_s21(m, f_hz, eps, q, gap_alpha), cache_dir)


def _by_layout(masks, f_hz, kind: str, settings: tuple, curve, cache_dir) -> np.ndarray:
    """curve(mask) of every mask. Cached on disk layout by layout, in one file per kind, f and settings,
    so any subset of known layouts is a lookup."""
    import hashlib
    import os
    from pathlib import Path
    sha = lambda b: hashlib.sha1(b).hexdigest()[:16]
    key = sha(np.asarray(f_hz, np.float64).tobytes() + repr(settings).encode())
    names = [sha(np.ascontiguousarray(m).tobytes()) for m in masks]
    path = Path(cache_dir) / f"{kind}_by_layout_{key}.npz" if cache_dir else None

    def read():
        if path is None or not path.exists():
            return {}
        with np.load(path) as z:
            return dict(zip(z["name"].tolist(), z["curve"]))

    known, new = read(), {}
    for name, m in zip(names, masks):
        if name not in known and name not in new:
            new[name] = curve(m)
    if new and path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        both = {**read(), **new}                       # another run may have added layouts meanwhile
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, name=np.array(list(both)), curve=np.stack(list(both.values())))
        os.replace(tmp, path)
    known.update(new)
    return np.stack([known[n] for n in names])


# ---- cavity model with capacitive gaps and 50-ohm ports ----

# Two variants, both set on training layouts only (about 100 strong coupled, 60 to 80 connected, 30 to 60 weak):
#   plain   no edge fields (runs s21db_strong_port*_s*);
#   fringe  every open edge gets the capacitance of a strip `fringe` mm wide, less where other metal is
#           close (factor 1 / (1 + h/s tanh(8 s/h)), s the gap), and carries extra current along itself,
#           edge_current times that of such a strip (current crowds at the edges). Without the extra current,
#           fringing makes the curve worse.
# gap multiplies the textbook gap capacitance; q covers losses other than the ports. The links act on the capacitance side of the eigenproblem: the links of
# cavity_modes (gap_alpha) are on the stiffness side, i.e. inductive, which fuses the pieces instead.
PORT_MODELS = {"plain": dict(eps=3.35, q=30.0, gap=2.0, fringe=0.0, edge_current=0.0),
               "fringe": dict(eps=3.4, q=50.0, gap=3.0, fringe=0.4, edge_current=1.6)}
PORT_GAP_MAX_PX = 8                # widest gap linked, 2 mm; the coupling decays as exp(-pi s / 2h)
PORT_K = 20
SUB_H = 0.508e-3                   # substrate height, m
Z0 = 50.0


def _open_faces(ix: np.ndarray, x_axis: bool):
    """For the two directions along axis 1 of a pixel index map (-1 = empty): (open edge faces, mm to the
    next metal). The outer faces of the feed stubs (x_axis) are the port planes, not open edges."""
    metal, pos = ix >= 0, np.arange(ix.shape[1])
    far = 10 ** 6
    nxt = np.minimum.accumulate(np.where(metal, pos, far)[:, ::-1], axis=1)[:, ::-1]
    prv = np.maximum.accumulate(np.where(metal, pos, -far), axis=1)
    right, left = np.full(ix.shape, far), np.full(ix.shape, far)
    right[:, :-1] = nxt[:, 1:] - pos[:-1] - 1
    left[:, 1:] = pos[1:] - prv[:, :-1] - 1
    for empty, end in ((right, -1), (left, 0)):
        face = metal & (empty > 0)
        if x_axis:
            face[:, end] = False
        yield face, np.clip(empty, 1, 400) * PIXEL_MM


def port_modes(mask: np.ndarray, gap: float, fringe: float = 0.0, edge_current: float = 0.0, k: int = PORT_K):
    """Eigenmodes of the metal pixels, L u = lam M u: L is the Neumann graph Laplacian (sheet
    inductance), M the identity (capacitance to ground) plus the capacitance across gaps between
    separate pieces of metal, a graph Laplacian too; fringe and edge_current as in PORT_MODELS. Gap capacitance per length over eps:
    gap / pi ln coth(pi s / 4h), the gap term of coupled microstrip lines. Modes are normalised to M.
    Returns lam and each mode's mean amplitude over the feed at port 1 and at port 2."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    from msyn.layout import _with_feeds, label_islands
    pm = _with_feeds(mask.astype(np.uint8), 2)
    labels, _ = label_islands(pm)
    m = pm.astype(bool)
    n = int(m.sum())
    idx = -np.ones(m.shape, int)
    idx[m] = np.arange(n)
    piece = labels[m]
    a_m = PIXEL_MM * 1e-3

    def laplacian(r, c, w):
        A = coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
        return diags(np.asarray(A.sum(1)).ravel()) - A

    metal, gaps, ground = [], [], np.ones(n)
    for ix in (idx, idx.T):
        line, pos = np.nonzero(ix >= 0)
        g = np.diff(pos) - 1
        same = np.diff(line) == 0
        p, q = ix[line[:-1], pos[:-1]], ix[line[1:], pos[1:]]
        t = same & (g == 0)
        metal.append((p[t], q[t], np.ones(t.sum())))
        t = same & (g > 0) & (g <= PORT_GAP_MAX_PX) & (piece[p] != piece[q])
        gaps.append((p[t], q[t], g[t]))
        if fringe > 0:
            h = SUB_H * 1e3
            for face, s in _open_faces(ix, x_axis=ix is idx):
                extra = np.where(face, fringe / PIXEL_MM / (1 + h / s * np.tanh(8 * s / h)), 0)
                ground[ix[face]] += extra[face]
                t = face[:-1] & face[1:]               # neighbours along the edge
                metal.append((ix[:-1][t], ix[1:][t], edge_current * np.minimum(extra[:-1], extra[1:])[t]))
    L = laplacian(*(np.concatenate(v) for v in zip(*metal)))
    r, c, g = (np.concatenate(v) for v in zip(*gaps))
    M = diags(ground).tocsc()
    if len(g):
        cap = gap / np.pi * np.log(1 / np.tanh(np.pi * g * a_m / (4 * SUB_H))) * SUB_H / a_m
        M = (M + laplacian(r, c, cap)).tocsc()
    lam, u = eigsh(L.tocsc(), k=min(k, n - 2), M=M, sigma=-1e-3, which="LM")
    rows = np.arange(m.shape[0])[FEED_ROWS]
    return lam, u[idx[rows, 0]].mean(0), u[idx[rows, -1]].mean(0)


def port_s21(mask: np.ndarray, f_hz: np.ndarray, model: str = "fringe") -> np.ndarray:
    """(F,) complex S21 between Z0 ports: the modes give the 2 x 2 impedance matrix, which gives S.
    Unlike cavity_s21 its level is absolute, and it is not zero for coupled layouts."""
    p = PORT_MODELS[model]
    lam, a1, a2 = port_modes(mask, p["gap"], p["fringe"], p["edge_current"])
    w = 2 * np.pi * np.asarray(f_hz, np.float64)[:, None]
    k2 = (w / C0 * PIXEL_MM * 1e-3) ** 2 * p["eps"] * (1 - 1j / p["q"])
    d = 1j * w * 4e-7 * np.pi * SUB_H / (lam[None] - k2)
    z11, z22, z21 = (d * a1 * a1).sum(1), (d * a2 * a2).sum(1), (d * a1 * a2).sum(1)
    return 2 * Z0 * z21 / ((z11 + Z0) * (z22 + Z0) - z21 ** 2)


def port_features(masks: np.ndarray, f_hz: np.ndarray, model: str = "fringe",
                  cache_dir: str | None = "data/cache") -> np.ndarray:
    """(n, F + 1) |S21| of port_s21 in dB floored at CAVITY_FLOOR_DB, over 40, then its peak; cached."""
    def curve(m):
        db = np.maximum(20 * np.log10(np.abs(port_s21(m, f_hz, model)) + 1e-12), CAVITY_FLOOR_DB) / 40
        return np.append(db, db.max()).astype(np.float32)
    return _by_layout(masks, f_hz, "port", (sorted(PORT_MODELS[model].items()), PORT_GAP_MAX_PX, PORT_K, SUB_H, Z0,
                                            CAVITY_FLOOR_DB), curve, cache_dir)


def port_poles(masks: np.ndarray, f_hz: np.ndarray, model: str = "fringe", K: int = 4,
               cache_dir: str | None = "data/cache") -> np.ndarray:
    """(n, 4 K + 1) raw pole numbers (surrogate.poles.encode, then d) of K pole pairs fitted to the
    complex S21 of port_s21; cached."""
    from surrogate import poles as PR

    def curve(m):
        p, r, d = PR.vector_fit(f_hz, port_s21(m, f_hz, model), K)
        return np.append(PR.encode(p, r), d).astype(np.float32)
    return _by_layout(masks, f_hz, "portpoles", (sorted(PORT_MODELS[model].items()), PORT_GAP_MAX_PX, PORT_K, SUB_H, Z0, K),
                      curve, cache_dir)


def port_mode_table(masks: np.ndarray, f_hz: np.ndarray, model: str = "fringe",
                    cache_dir: str | None = "data/cache") -> np.ndarray:
    """(n, PORT_K * 3) lam, a1, a2 of each mode of port_modes, by rising lam; cached. Signs are set so
    that the larger of a1 and a2 is positive, which a left-right flip keeps."""
    p = PORT_MODELS[model]

    def modes(m):
        lam, a1, a2 = port_modes(m, p["gap"], p["fringe"], p["edge_current"])
        o = np.argsort(lam)
        lam, a = np.maximum(lam[o], 0), np.stack([a1[o], a2[o]])
        a = a * np.where(np.take_along_axis(a, np.abs(a).argmax(0)[None], 0)[0] < 0, -1, 1)
        out = np.zeros((PORT_K, 3))
        out[:, 0] = 1e3                                          # unused slots: far above the band
        out[:len(lam)] = np.stack([lam, *a], axis=1)
        return out.ravel().astype(np.float32)
    return _by_layout(masks, f_hz, "portmodes", (sorted(PORT_MODELS[model].items()), PORT_GAP_MAX_PX, PORT_K, SUB_H),
                      modes, cache_dir)
