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
    args = ap.parse_args()
    layouts, report = G.sample(args.n, args.seed, frac_min=args.frac_min)
    G.write(layouts, report, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
