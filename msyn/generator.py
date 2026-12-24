"""Random subtractive-rectangle layouts, sampled to cover metal fraction and connectivity.

Base generator (one layout):
  * number of cuts N from 1 to 12, weighted toward 3 to 8;
  * each cut is a block (probability 1 - p_slot) or a slot (p_slot):
      - block: side lengths log-uniform from 0.5 to 30 mm;
      - slot: width 0.25 to 1 mm (1 to 4 pixels, uniform), length log-uniform
        from 2 to 30 mm, horizontal or vertical with equal probability.
    Centres are uniform in the design area; edges are snapped to the 0.25 mm grid
    and clipped to the area. Slots make the narrow gaps that couple separate
    pieces of metal (series gaps, coupled lines, gap-coupled resonators).

Sampling: layouts are accepted into quotas so the set fills equal-count bins of
metal fraction (default 8 bins from 20% to 100%) and, in every bin, fixed shares
of three connectivity classes:
  * connected: a metal path joins the feeds;
  * coupled: no metal path, but the feeds are joined across gaps no wider than
    coupled_max_mm (default 1 mm), so the signal couples capacitively;
  * isolated: every path crosses a wider gap.
Coupled layouts split into strong (length / width of the gap, layout.port_gap_lw, at
least strong_lw, default 12) and weak; weak ones get weak_share of the coupled quota.
Gap width alone says little: most coupled layouts with short gaps behave like isolated
ones. Layouts where separate pieces of metal touch at a corner only are rejected:
the labels call them unconnected, but openEMS conducts through the corner.
Exact duplicates are dropped, including mirror images of a layout already accepted.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from msyn import layout as L

N_WEIGHTS = np.array([1, 1, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1], dtype=float)   # N = 1..12
SIDE_MIN, SIDE_MAX = 0.5, 30.0                                            # block sides, mm
SLOT_WIDTH_PX = (1, 4)                                                    # 0.25 to 1 mm
SLOT_LEN_MIN, SLOT_LEN_MAX = 2.0, 30.0                                    # mm
CLASSES = ("connected", "coupled", "isolated")


def _log_uniform(rng, lo, hi, size=None):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size=size))


def random_cuts(rng: np.random.Generator, p_slot: float = 0.4, n_cuts: int | None = None) -> list[L.Cut]:
    n = n_cuts or rng.choice(np.arange(1, 13), p=N_WEIGHTS / N_WEIGHTS.sum())
    cuts = []
    for _ in range(n):
        c = rng.uniform(L.X0, -L.X0, size=2)
        if rng.random() < p_slot:
            width = rng.integers(SLOT_WIDTH_PX[0], SLOT_WIDTH_PX[1] + 1)
            length = max(int(round(_log_uniform(rng, SLOT_LEN_MIN, SLOT_LEN_MAX) / L.PITCH)), 1)
            px = np.array([length, width] if rng.random() < 0.5 else [width, length])
        else:
            side = _log_uniform(rng, SIDE_MIN, SIDE_MAX, size=2)
            px = np.maximum(np.round(side / L.PITCH), 2).astype(int)       # >= 0.5 mm
        lo = np.round((c - px * L.PITCH / 2 - L.X0) / L.PITCH).astype(int)
        lo, hi = np.clip(lo, 0, L.N), np.clip(lo + px, 0, L.N)             # clip to the area
        w, h = (hi - lo) * L.PITCH
        cx, cy = L.X0 + (lo + hi) * L.PITCH / 2
        cuts.append(L.Cut(float(cx), float(cy), float(w), float(h)))
    return cuts


def all_cuts_count(cuts: list[L.Cut], mask: np.ndarray) -> bool:
    """True if every cut removes metal that no other cut removes, so none is redundant."""
    return all((L.rasterize(cuts[:i] + cuts[i + 1:]) != mask).any() for i in range(len(cuts)))


def mask_key(mask: np.ndarray) -> str:
    """Hash shared by a mask and its top-bottom, left-right and double flips."""
    variants = (mask, mask[::-1], mask[:, ::-1], mask[::-1, ::-1])
    return min(hashlib.sha1(np.packbits(v).tobytes()).hexdigest() for v in variants)


def connectivity_class(d: dict, coupled_max_mm: float) -> str:
    if d["port_connected"]:
        return "connected"
    gap = d["port_gap_mm"]
    return "coupled" if gap is not None and gap <= coupled_max_mm + 1e-9 else "isolated"


def _split(total: int, shares: tuple[float, ...]) -> list[int]:
    """Integer counts in the given shares that add up to total (largest remainder)."""
    raw = np.asarray(shares) / sum(shares) * total
    out = np.floor(raw).astype(int)
    for i in np.argsort(out - raw)[: total - out.sum()]:
        out[i] += 1
    return out.tolist()


def sample(n: int, seed: int, n_bins: int = 8, frac_min: float = 0.2,
           shares: tuple[float, float, float] = (0.6, 0.3, 0.1),
           coupled_max_mm: float = 1.0, p_slot: float = 0.4,
           strong_lw: float = 12.0, weak_share: float = 0.2,
           max_tries: int = 500_000, n_cuts: int | None = None) -> tuple[list[dict], dict]:
    """Draw n layouts filling the metal-fraction and connectivity quotas.

    shares: fractions of (connected, coupled, isolated) layouts in every bin.
    strong_lw, weak_share: a coupled layout is strong if its gap's length / width is at least
        strong_lw; weak ones fill weak_share of every bin's coupled quota.
    n_cuts: give every layout exactly this many cuts, none of them redundant.
    Returns (layouts, report). Each layout is a dict with its cuts and descriptors.
    """
    rng = np.random.default_rng(seed)
    edges = np.linspace(frac_min, 1.0, n_bins + 1)
    quota = {}
    for b, nb in enumerate(_split(n, (1,) * n_bins)):
        for cls, q in zip(CLASSES, _split(nb, shares)):
            if cls == "coupled":
                quota[(b, "strong")], quota[(b, "weak")] = _split(q, (1 - weak_share, weak_share))
            else:
                quota[(b, cls)] = q
    max_gap_px = int(round(coupled_max_mm / L.PITCH)) + 1

    seen, layouts, tries = set(), [], 0
    while sum(quota.values()) > 0 and tries < max_tries:
        tries += 1
        cuts = random_cuts(rng, p_slot, n_cuts)
        mask = L.rasterize(cuts)
        f = float(mask.mean())
        if f < frac_min:
            continue
        b = min(int(np.searchsorted(edges, f, side="right") - 1), n_bins - 1)
        wanted = [k for k in ("connected", "strong", "weak", "isolated") if quota[(b, k)] > 0]
        if not wanted:
            continue
        if wanted == ["strong"] and L.port_gap_lw(mask) < strong_lw:   # the rarest kind: skip the slow gap search
            continue
        d = L.descriptors(mask, max_gap_px=max_gap_px)
        cls = connectivity_class(d, coupled_max_mm)
        slot = (b, cls if cls != "coupled" else "strong" if d["port_gap_lw"] >= strong_lw else "weak")
        if quota[slot] <= 0 or L.corner_contacts(mask)[0]:
            continue
        key = mask_key(mask)
        if key in seen or (n_cuts and not all_cuts_count(cuts, mask)):
            continue
        seen.add(key)
        quota[slot] -= 1
        layouts.append({"cuts": [asdict(c) for c in cuts], "descriptors": d,
                        "bin": b, "class": cls, "mask_key": key})
    report = {"seed": seed, "tries": tries, "accepted": len(layouts),
              "settings": {"n_bins": n_bins, "frac_min": frac_min, "shares": list(shares),
                           "coupled_max_mm": coupled_max_mm, "p_slot": p_slot,
                           "strong_lw": strong_lw, "weak_share": weak_share, "n_cuts": n_cuts},
              "unfilled": {f"bin{b}_{c}": int(q) for (b, c), q in quota.items() if q > 0},
              "bin_edges": edges.tolist()}
    return layouts, report


def _sample_job(kw: dict) -> tuple[list[dict], dict]:
    return sample(**kw)


def sample_parallel(n: int, seed: int, jobs: int, exclude: set[str] = frozenset(), n_bins: int = 8,
                    **kw) -> tuple[list[dict], dict]:
    """sample() split over processes with seeds seed * 1000 + job, merged bin by bin.

    Every job draws slightly more than its part, so that duplicates between jobs and
    layouts whose mask_key is in exclude can be dropped. The result depends on jobs.
    """
    from concurrent.futures import ProcessPoolExecutor
    per_job = n_bins * (-(-n // (jobs * n_bins)) + 1)
    seeds = [seed * 1000 + j for j in range(jobs)]
    with ProcessPoolExecutor(jobs) as ex:
        parts = list(ex.map(_sample_job, [dict(n=per_job, seed=s, n_bins=n_bins, **kw) for s in seeds]))
    want = dict(enumerate(_split(n, (1,) * n_bins)))
    seen, layouts = set(exclude), []
    pools = [iter(p[0]) for p in parts]
    while pools:                                       # one layout from each job in turn
        for it in list(pools):
            lay = next(it, None)
            if lay is None:
                pools.remove(it)
            elif want[lay["bin"]] > 0 and lay["mask_key"] not in seen:
                seen.add(lay["mask_key"])
                want[lay["bin"]] -= 1
                layouts.append(lay)
    report = {**parts[0][1], "seed": seed, "job_seeds": seeds, "tries": sum(p[1]["tries"] for p in parts),
              "accepted": len(layouts), "unfilled": {f"bin{b}": q for b, q in want.items() if q > 0}}
    return layouts, report


def write(layouts: list[dict], report: dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, lay in enumerate(layouts):
        name = f"L{i:05d}"
        (out / f"{name}.json").write_text(json.dumps({"name": name, **lay}, indent=1))
    (out / "report.json").write_text(json.dumps(report, indent=2))
