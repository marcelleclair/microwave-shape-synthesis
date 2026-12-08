"""Random subtractive-rectangle layouts, sampled to cover metal fraction and connectivity.

Base generator (one layout):
  * number of cuts N from 1 to 12, weighted toward 3 to 8;
  * each cut: centre uniform in the design area, side lengths log-uniform from
    0.5 to 20 mm, edges snapped to the 0.25 mm grid and clipped to the area.

Sampling: layouts are accepted into quotas so the set fills equal-count bins of
metal fraction (default 10 bins from 20% to 100%) with a fixed share of
port-connected layouts (default 80%) in every bin. Exact duplicates are dropped,
including layouts that are mirror images of one already accepted.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from msyn import layout as L

N_WEIGHTS = np.array([1, 1, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1], dtype=float)   # N = 1..12
SIDE_MIN, SIDE_MAX = 0.5, 20.0                                            # mm


def random_cuts(rng: np.random.Generator) -> list[L.Cut]:
    n = rng.choice(np.arange(1, 13), p=N_WEIGHTS / N_WEIGHTS.sum())
    cuts = []
    for _ in range(n):
        c = rng.uniform(L.X0, -L.X0, size=2)
        side = np.exp(rng.uniform(np.log(SIDE_MIN), np.log(SIDE_MAX), size=2))
        px = np.maximum(np.round(side / L.PITCH), 2).astype(int)           # >= 0.5 mm
        lo = np.round((c - px * L.PITCH / 2 - L.X0) / L.PITCH).astype(int)
        lo, hi = np.clip(lo, 0, L.N), np.clip(lo + px, 0, L.N)             # clip to the area
        w, h = (hi - lo) * L.PITCH
        cx, cy = L.X0 + (lo + hi) * L.PITCH / 2
        cuts.append(L.Cut(float(cx), float(cy), float(w), float(h)))
    return cuts


def mask_key(mask: np.ndarray) -> str:
    """Hash shared by a mask and its top-bottom, left-right and double flips."""
    variants = (mask, mask[::-1], mask[:, ::-1], mask[::-1, ::-1])
    return min(hashlib.sha1(np.packbits(v).tobytes()).hexdigest() for v in variants)


def sample(n: int, seed: int, n_bins: int = 10, frac_min: float = 0.2,
           connected_share: float = 0.8, max_tries: int = 200_000) -> tuple[list[dict], dict]:
    """Draw n layouts filling the metal-fraction and connectivity quotas.

    Returns (layouts, report). Each layout is a dict with its cuts and descriptors.
    """
    rng = np.random.default_rng(seed)
    edges = np.linspace(frac_min, 1.0, n_bins + 1)
    per_bin = np.full(n_bins, n // n_bins)
    per_bin[: n % n_bins] += 1
    quota_conn = np.round(per_bin * connected_share).astype(int)
    quota = {(b, True): quota_conn[b] for b in range(n_bins)}
    quota.update({(b, False): per_bin[b] - quota_conn[b] for b in range(n_bins)})

    seen, layouts, tries = set(), [], 0
    while sum(quota.values()) > 0 and tries < max_tries:
        tries += 1
        cuts = random_cuts(rng)
        mask = L.rasterize(cuts)
        d = L.descriptors(mask)
        f = d["metal_fraction"]
        if f < frac_min:
            continue
        b = min(int(np.searchsorted(edges, f, side="right") - 1), n_bins - 1)
        slot = (b, d["port_connected"])
        if quota[slot] <= 0:
            continue
        key = mask_key(mask)
        if key in seen:
            continue
        seen.add(key)
        quota[slot] -= 1
        layouts.append({"cuts": [asdict(c) for c in cuts], "descriptors": d,
                        "bin": b, "mask_key": key})
    report = {"seed": seed, "tries": tries, "accepted": len(layouts),
              "unfilled": {f"bin{b}_{'conn' if c else 'open'}": int(q)
                           for (b, c), q in quota.items() if q > 0},
              "bin_edges": edges.tolist()}
    return layouts, report


def write(layouts: list[dict], report: dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, lay in enumerate(layouts):
        name = f"L{i:05d}"
        (out / f"{name}.json").write_text(json.dumps({"name": name, **lay}, indent=1))
    (out / "report.json").write_text(json.dumps(report, indent=2))
