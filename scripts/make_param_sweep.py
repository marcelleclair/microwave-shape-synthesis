"""One-at-a-time sweep of every cut parameter (cx, cy, w, h) of a base layout.

Writes the base and, for each parameter of each cut, the layouts with that parameter
alone moved by -4..-1 and +1..+4 steps (1 + 32 n layouts for n cuts). Simulate them
with run_set.py and plot with plot_param_sweep.py.

Usage:
  # random base with 4 separate cuts and joined ports
  python scripts/make_param_sweep.py --random 4 --seed 0 --step 1 --out layouts/four_cut_sweep
  # given base: the centred 15 x 15 mm square
  python scripts/make_param_sweep.py --cuts "0,0,15,15" --step 1.5 --out layouts/square_sweep
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msyn.layout import PITCH, SIZE, Cut, descriptors, rasterize      # noqa: E402

PARAMS = ("cx", "cy", "w", "h")
N_STEPS = 4


def valid(c, step):
    """Every step of every parameter stays inside the design area with positive size."""
    reach = N_STEPS * step
    return all(c[s] - reach >= 4 * PITCH - 1e-9
               and abs(c[q]) + c[s] / 2 + reach <= SIZE / 2 + 1e-9      # a size step moves an edge half as far
               for q, s in (("cx", "w"), ("cy", "h")))


def separate(a, b, gap=1.0):
    """At least `gap` mm of metal between two cuts."""
    return (abs(a["cx"] - b["cx"]) >= (a["w"] + b["w"]) / 2 + gap
            or abs(a["cy"] - b["cy"]) >= (a["h"] + b["h"]) / 2 + gap)


def random_base(n, seed, step, side_max=12.0):
    """First draw of n valid, separate cuts (edges on the grid) that leaves the ports joined."""
    rng = np.random.default_rng(seed)
    lo = int(round((N_STEPS * step + 4 * PITCH) / PITCH))
    while True:
        cuts = []
        for _ in range(n):
            w, h = rng.integers(lo, int(side_max / PITCH) + 1, 2)
            ix, iy = rng.integers(0, int(SIZE / PITCH) - w + 1), rng.integers(0, int(SIZE / PITCH) - h + 1)
            cuts.append({"cx": float((ix + w / 2) * PITCH - SIZE / 2), "cy": float((iy + h / 2) * PITCH - SIZE / 2),
                         "w": float(w * PITCH), "h": float(h * PITCH)})
        if (all(valid(c, step) for c in cuts)
                and all(separate(a, b) for i, a in enumerate(cuts) for b in cuts[:i])
                and descriptors(rasterize([Cut(**c) for c in cuts]))["port_connected"]):
            return sorted(cuts, key=lambda c: (c["cx"], c["cy"]))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--random", type=int, metavar="N", help="random base with N cuts")
    g.add_argument("--cuts", help='base cuts as "cx,cy,w,h;cx,cy,w,h;..." in mm')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step", type=float, required=True, help="mm, a multiple of 0.5")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert args.step % (2 * PITCH) == 0, "size steps move each edge by half a step: use a multiple of 0.5 mm"
    if args.cuts:
        base = [dict(zip(PARAMS, map(float, c.split(",")))) for c in args.cuts.split(";")]
        assert all(valid(c, args.step) for c in base), "a step leaves the design area or shrinks a cut below 1 mm"
    else:
        base = random_base(args.random, args.seed, args.step)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = [("L_base", None, None, 0)]
    for i in range(len(base)):
        prefix = f"c{i + 1}_" if len(base) > 1 else ""
        cases += [(f"L_{prefix}{p}_{'m' if k < 0 else 'p'}{abs(k)}", i, p, k)
                  for p in PARAMS for k in range(-N_STEPS, N_STEPS + 1) if k]
    for name, i, p, k in cases:
        cuts = [dict(c) for c in base]
        if k:
            cuts[i][p] += k * args.step
        for c in cuts:                                        # on grid, not clipped
            assert (rasterize([Cut(**c)]) == 0).sum() * PITCH ** 2 == c["w"] * c["h"], name
        d = descriptors(rasterize([Cut(**c) for c in cuts]))
        cls = "connected" if d["port_connected"] else "coupled" if d["port_gap_mm"] else "isolated"
        (out / f"{name}.json").write_text(json.dumps(
            {"name": name, "cut": i, "param": p, "step": k, "step_mm": args.step, "cuts": cuts,
             "class": cls, "descriptors": d}, indent=1))
        if not k or cls != "connected":
            print(name, cls, f"metal {d['metal_fraction']:.3f}", cuts if not k else "")
    print(f"{len(cases)} layouts")


if __name__ == "__main__":
    main()
