"""Generate a sampled set of random layouts as one JSON file per layout.

Usage: python scripts/generate_layouts.py --n 50 --seed 1 --out layouts/ringdown_study
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msyn import generator as G     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac-min", type=float, default=0.2,
                    help="lower edge of the metal-fraction bins")
    ap.add_argument("--shares", type=float, nargs=3, default=(0.6, 0.3, 0.1),
                    metavar=("CONNECTED", "COUPLED", "ISOLATED"),
                    help="share of each connectivity class in every metal-fraction bin")
    ap.add_argument("--coupled-max-mm", type=float, default=1.0,
                    help="widest gap a coupled layout may cross between the feeds")
    ap.add_argument("--strong-lw", type=float, default=12.0,
                    help="a coupled layout is strong if its gap's length / width is at least this")
    ap.add_argument("--weak-share", type=float, default=0.2, help="share of the coupled quota for weak ones")
    ap.add_argument("--p-slot", type=float, default=0.4,
                    help="probability that a cut is a thin slot instead of a block")
    ap.add_argument("--n-cuts", type=int, default=None,
                    help="exactly this many cuts in every layout, none redundant (default: 1 to 12)")
    ap.add_argument("--max-tries", type=int, default=500_000, help="give up filling the quotas after this many draws")
    args = ap.parse_args()
    layouts, report = G.sample(args.n, args.seed, frac_min=args.frac_min,
                               shares=tuple(args.shares), coupled_max_mm=args.coupled_max_mm,
                               p_slot=args.p_slot, strong_lw=args.strong_lw,
                               weak_share=args.weak_share, n_cuts=args.n_cuts,
                               max_tries=args.max_tries)
    G.write(layouts, report, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
