"""Subtractive-rectangle layouts on the fixed design grid.

Coordinates are millimetres with the origin at the centre of the design area.
x runs from port 1 (left, x = -15) to port 2 (right, x = +15).
The mask is indexed mask[iy, ix]; pixel (iy, ix) covers
x in [X0 + ix*PITCH, X0 + (ix+1)*PITCH] and likewise for y.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIZE = 30.0          # design area edge length, mm
PITCH = 0.25         # geometry grid, mm
N = int(round(SIZE / PITCH))   # 120 pixels per side
X0 = -SIZE / 2       # left / bottom edge of the design area


@dataclass(frozen=True)
class Cut:
    """An axis-aligned rectangle of removed metal: centre (cx, cy), size (w, h), mm."""
    cx: float
    cy: float
    w: float
    h: float

    def pixel_bounds(self) -> tuple[int, int, int, int]:
        """(ix0, ix1, iy0, iy1), half-open, snapped to the grid and clipped."""
        def snap(v: float) -> int:
            return int(np.clip(round((v - X0) / PITCH), 0, N))
        return (snap(self.cx - self.w / 2), snap(self.cx + self.w / 2),
                snap(self.cy - self.h / 2), snap(self.cy + self.h / 2))


def rasterize(cuts: list[Cut]) -> np.ndarray:
    """Binary metal mask, shape (N, N), 1 = metal."""
    mask = np.ones((N, N), dtype=np.uint8)
    for c in cuts:
        ix0, ix1, iy0, iy1 = c.pixel_bounds()
        mask[iy0:iy1, ix0:ix1] = 0
    return mask


def mask_to_rects(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Cover the metal pixels with few rectangles (ix0, ix1, iy0, iy1), half-open.

    Runs of metal are found per row; a run identical to one in the row below
    extends that rectangle instead of starting a new one.
    """
    rects = []
    active: dict[tuple[int, int], int] = {}   # (ix0, ix1) -> first row
    for iy in range(mask.shape[0] + 1):
        runs = set()
        if iy < mask.shape[0]:
            row = np.concatenate(([0], mask[iy].astype(np.int8), [0]))
            d = np.diff(row)
            runs = set(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
        for run in list(active):
            if run not in runs:
                rects.append((int(run[0]), int(run[1]), active.pop(run), iy))
        for run in runs:
            active.setdefault(run, iy)
    return rects


def label_islands(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 4-connected metal regions; returns (labels, count), 0 = no metal.

    Union-find over the horizontal metal runs of each row: two runs in adjacent
    rows belong together when their column ranges overlap.
    """
    runs = []                                   # (row, start, stop) per run
    row_runs = []                               # indices into runs, per row
    for iy in range(mask.shape[0]):
        d = np.diff(np.concatenate(([0], mask[iy].astype(np.int8), [0])))
        starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        row_runs.append(range(len(runs), len(runs) + len(starts)))
        runs.extend((iy, a, b) for a, b in zip(starts, stops))
    parent = list(range(len(runs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for iy in range(1, mask.shape[0]):
        prev, cur = row_runs[iy - 1], row_runs[iy]
        j = prev.start
        for i in cur:                           # both lists are sorted by start
            _, a, b = runs[i]
            while j < prev.stop and runs[j][2] <= a:
                j += 1
            k = j
            while k < prev.stop and runs[k][1] < b:
                parent[find(i)] = find(k)
                k += 1
    labels = np.zeros(mask.shape, dtype=np.int32)
    roots = {}
    for i, (iy, a, b) in enumerate(runs):
        labels[iy, a:b] = roots.setdefault(find(i), len(roots) + 1)
    return labels, len(roots)


def _with_feeds(mask: np.ndarray, port_halfwidth_px: int) -> np.ndarray:
    """The mask with one extra column on each side holding the feed line ends."""
    mid = N // 2
    padded = np.zeros((N, N + 2), dtype=np.uint8)
    padded[:, 1:-1] = mask
    padded[mid - port_halfwidth_px: mid + port_halfwidth_px, [0, -1]] = 1
    return padded


def _feeds_joined(padded: np.ndarray, port_halfwidth_px: int) -> bool:
    labels, _ = label_islands(padded)
    mid = N // 2
    rows = slice(mid - port_halfwidth_px, mid + port_halfwidth_px)
    return bool(labels[rows, 0][0] == labels[rows, -1][0])


def feed_metal(mask: np.ndarray, port_halfwidth_px: int = 2) -> np.ndarray:
    """(2, N, N) uint8 maps of the metal joined to feed 1 (left) and to feed 2 (right).

    The two maps are equal when a metal path joins the feeds. Metal in neither is floating."""
    labels, _ = label_islands(_with_feeds(mask, port_halfwidth_px))
    mid = N // 2
    inner = labels[:, 1:-1]
    return np.stack([inner == labels[mid, 0], inner == labels[mid, -1]]).astype(np.uint8)


def _gap_bridges(m: np.ndarray, g: int, min_facing: int) -> np.ndarray:
    """Empty pixels lying in a gap of at most g pixels between metal on their left
    and right, in runs at least min_facing pixels long along the gap.

    Works along axis 1 (x); call it on the transpose for gaps along y.
    """
    idx = np.arange(m.shape[1])
    left = np.maximum.accumulate(np.where(m, idx, -10**6), axis=1)
    right = np.minimum.accumulate(np.where(m, idx, 10**6)[:, ::-1], axis=1)[:, ::-1]
    bridge = (m == 0) & (right - left - 1 <= g)
    # Opening along the gap (axis 0): keep only runs of at least min_facing pixels.
    core = bridge.copy()
    for s in range(1, min_facing):
        core[:-s] &= bridge[s:]
        core[-s:] = False
    kept = core.copy()
    for s in range(1, min_facing):
        kept[s:] |= core[:-s]
    return kept


def port_gap_px(mask: np.ndarray, port_halfwidth_px: int = 2, max_gap_px: int = 8,
                min_facing_px: int = 4) -> int | None:
    """Narrowest gap, in pixels, that the signal must cross from feed 1 to feed 2.

    0 means a metal path joins the feeds. g > 0 means the feeds join once gaps of at
    most g pixels are bridged, where a gap counts only if it runs straight across
    (in x or y) between two metal edges facing each other along at least
    min_facing_px pixels (default 1 mm, about the feed width). The feed lines count
    as metal, so a cut across a feed end is a gap too. Corner-to-corner proximity
    does not count: it couples too weakly to carry the signal. None means no
    coupling path with gaps up to max_gap_px.
    """
    padded = _with_feeds(mask, port_halfwidth_px)
    if _feeds_joined(padded, port_halfwidth_px):
        return 0
    for g in range(1, max_gap_px + 1):
        bridged = (padded
                   | _gap_bridges(padded, g, min_facing_px)         # gaps across x
                   | _gap_bridges(padded.T, g, min_facing_px).T)    # gaps across y
        if _feeds_joined(bridged.astype(np.uint8), port_halfwidth_px):
            return g
    return None


def _widest_path(links: dict[tuple[int, int], float], s: int, t: int) -> float:
    """Best route from s to t over weighted links, rated by its weakest link; 0 if there is none."""
    parent = {}

    def find(i):
        while parent.setdefault(i, i) != i:
            i = parent[i]
        return i

    for (a, b), v in sorted(links.items(), key=lambda kv: -kv[1]):
        parent[find(a)] = find(b)
        if find(s) == find(t):
            return float(v)
    return 0.0


def port_gap_lw(mask: np.ndarray, port_halfwidth_px: int = 2, max_gap_px: int = 8) -> float:
    """Length / width of the gap the signal must cross between the feeds.

    Length is measured along the gap (how far the two edges face each other), width across
    it. Two pieces of metal are linked by the sum of 1 / width over every pixel row or column
    where they face each other straight across at most max_gap_px empty pixels, which is
    length / width for a uniform gap and adds up gaps of different widths. When the signal
    must cross several gaps, the result is the weakest link of the best route. The feed lines
    count as metal. 0 means no such route, or feeds joined by metal (no gap to cross).
    """
    padded = _with_feeds(mask, port_halfwidth_px)
    labels, _ = label_islands(padded)
    s, t = int(labels[N // 2, 0]), int(labels[N // 2, -1])
    if s == t:
        return 0.0
    links = {}
    for lab in (labels, labels.T):
        line, pos = np.nonzero(lab)                 # metal pixels, line by line
        width = np.diff(pos) - 1
        k = np.flatnonzero((np.diff(line) == 0) & (width > 0) & (width <= max_gap_px))
        a, b = lab[line[k], pos[k]], lab[line[k + 1], pos[k + 1]]
        for i, j, w in zip(np.minimum(a, b), np.maximum(a, b), width[k]):
            if i != j:
                links[(int(i), int(j))] = links.get((int(i), int(j)), 0.0) + 1 / float(w)
    return _widest_path(links, s, t)


def corner_contacts(mask: np.ndarray, port_halfwidth_px: int = 2) -> tuple[bool, bool]:
    """(any, joins_feeds): whether separate pieces of metal touch at a corner only, and
    whether the feeds are joined through such contacts but not by a proper metal path.

    label_islands treats these pieces as separate, but openEMS conducts through the shared
    corner, so connectivity labels are wrong where joins_feeds is true.
    """
    labels, _ = label_islands(_with_feeds(mask, port_halfwidth_px))
    a, b, c, d = labels[:-1, :-1], labels[:-1, 1:], labels[1:, :-1], labels[1:, 1:]
    links = {}
    for p, q, o1, o2 in ((a, d, b, c), (b, c, a, d)):
        k = (p > 0) & (q > 0) & (o1 == 0) & (o2 == 0) & (p != q)
        links.update({(int(i), int(j)): 1.0 for i, j in zip(p[k], q[k])})
    s, t = int(labels[N // 2, 0]), int(labels[N // 2, -1])
    return bool(links), s != t and _widest_path(links, s, t) > 0


def descriptors(mask: np.ndarray, port_halfwidth_px: int = 2, max_gap_px: int = 8) -> dict:
    """Metal fraction, port-to-port connectivity, coupling gap (width, and length / width) and island count."""
    _, n_islands = label_islands(mask)
    gap = port_gap_px(mask, port_halfwidth_px, max_gap_px)
    return {
        "metal_fraction": float(mask.mean()),
        "port_connected": gap == 0,
        "port_gap_mm": None if gap is None else gap * PITCH,
        "port_gap_lw": 0.0 if gap == 0 else port_gap_lw(mask, port_halfwidth_px),
        "n_islands": int(n_islands),
    }


def load_layout(path: str | Path) -> list[Cut]:
    data = json.loads(Path(path).read_text())
    return [Cut(**c) for c in data["cuts"]]
