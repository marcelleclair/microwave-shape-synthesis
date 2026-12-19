"""How many pole pairs does each layout's S21 need? (step 1 of the Feng et al. experiments)

Feng et al. (IEEE TMTT 64(1), 2016) fit every sample with the fewest poles that reach an error
threshold, and the spread of that minimum order is what makes a fixed-order pole output hard to
learn. This script vector-fits S21 of every layout with 1 to --kmax pole pairs, on the plain
frequency axis (--fscale 1) and on Feng's shifted axis (--fscale 0.3 maps 2 to 4 GHz to 0.9 to
1.1), and reports the minimum order per layout for each tolerance, by connectivity class.

For a one-at-a-time sweep set (layout names L_base, L_c1_cx_m4 ... L_c4_h_p4, from
make_param_sweep.py) it also prints the minimum order along each sweep and plots the in-band pole
frequencies against the step, which shows whether poles move continuously (Feng's premise).

Run with the PyTorch venv (needs h5py; matplotlib for the plots):
  ~/pytorch/.venv/bin/python scripts/pole_order_study.py data/two_cut.h5 data/four_cut.h5 data/pilot.h5 \
      --out runs/pole_order
  ~/pytorch/.venv/bin/python scripts/pole_order_study.py data/four_cut_sweep.h5 --out runs/pole_order_sweep

Writes into --out, per set: <set>_errors.npz (complex and dB fit error, layout x scale x K),
<set>_order.png (histograms), <set>_sweep.png for sweep sets, and summary.json with every table.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from surrogate import data as D                   # noqa: E402
from surrogate import poles as PR                 # noqa: E402

FLOOR = -40.0
SWEEP = re.compile(r"^L_c(\d+)_(cx|cy|w|h)_([mp])(\d+)$")


def db(S):
    return np.maximum(20 * np.log10(np.abs(S) + 1e-12), FLOOR)


def fit_all(f, S, kmax, scales, iters):
    """Fit every row with 1..kmax pairs on each scale; errors (n, len(scales), kmax) and the fits."""
    n = len(S)
    err_c, err_db = np.full((n, len(scales), kmax), np.nan), np.full((n, len(scales), kmax), np.nan)
    fits = {}
    t0 = time.perf_counter()
    for i, y in enumerate(S):
        for a, sc in enumerate(scales):
            for K in range(1, kmax + 1):
                p, r, d = PR.vector_fit(f, y, K, iters, sc)
                g = PR.response(f, p, r, d, sc)
                err_c[i, a, K - 1] = np.mean(np.abs(g - y))
                err_db[i, a, K - 1] = np.mean(np.abs(db(g) - db(y)))
                fits[i, a, K] = (p, r, d)
        if (i + 1) % 100 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n} layouts, {time.perf_counter() - t0:.0f} s", flush=True)
    return err_c, err_db, fits


def min_order(err, tol):
    """Smallest K (1-based) with err <= tol per row of err (n, kmax); kmax + 1 if none reaches it."""
    ok = err <= tol
    return np.where(ok.any(1), ok.argmax(1) + 1, err.shape[1] + 1)


def sweep_tracks(names):
    """{(cut, param): [(step, index), ...]} with the base layout at step 0."""
    base = [i for i, n in enumerate(names) if n == "L_base"]
    tracks = {}
    for i, n in enumerate(names):
        m = SWEEP.match(n)
        if m:
            step = int(m[4]) * (-1 if m[3] == "m" else 1)
            tracks.setdefault((int(m[1]), m[2]), []).append((step, i))
    for k in tracks:
        tracks[k] = sorted(tracks[k] + [(0, base[0])] if base else tracks[k])
    return tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+", help="packed HDF5 sets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--fscale", type=float, nargs="+", default=[1.0, 0.3])
    ap.add_argument("--tol", type=float, nargs="+", default=[0.005, 0.01, 0.02],
                    help="mean complex error thresholds (mesh noise floor about 0.019)")
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--limit", type=int, default=None, help="fit only the first N layouts of each set")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
        print("matplotlib not found: no plots")

    summary = {}
    for path in args.data:
        name = Path(path).stem
        sp = D.load(path)
        if args.limit:
            sp = sp.subset(np.arange(min(args.limit, len(sp))))
        S = sp.y[:, 2] + 1j * sp.y[:, 3]
        cls = sp.meta["class"]
        print(f"{name}: {len(sp)} layouts, K = 1..{args.kmax}, fscale {args.fscale}")
        err_c, err_db, fits = fit_all(sp.f, S, args.kmax, args.fscale, args.iters)
        np.savez(out / f"{name}_errors.npz", name=sp.name, cls=cls, fscale=args.fscale,
                 err_complex=err_c, err_db=err_db)

        res = {"n": len(sp), "mean_error_by_K": {}, "min_order": {}}
        for a, sc in enumerate(args.fscale):
            res["mean_error_by_K"][f"fscale={sc}"] = {
                c: {"complex": err_c[cls == c, a].mean(0).round(4).tolist(),
                    "db": err_db[cls == c, a].mean(0).round(3).tolist()} for c in np.unique(cls)}
            for tol in args.tol:
                mo = min_order(err_c[:, a], tol)
                key = f"fscale={sc} tol={tol}"
                res["min_order"][key] = {c: np.bincount(mo[cls == c], minlength=args.kmax + 2)[1:].tolist()
                                         for c in np.unique(cls)}
                line = "  ".join(f"{c}: median {np.median(mo[cls == c]):.0f}, "
                                 f"5-95% {np.percentile(mo[cls == c], 5):.0f}-{np.percentile(mo[cls == c], 95):.0f}, "
                                 f"none reach {np.mean(mo[cls == c] > args.kmax):.0%}"
                                 for c in np.unique(cls))
                print(f"  {key}: {line}")
        res["note"] = "min_order counts are for K = 1..kmax, then a last bin for layouts that no K up to kmax fits"

        if plt is not None:
            fig, axes = plt.subplots(len(args.fscale), len(args.tol), figsize=(3.4 * len(args.tol), 2.8 * len(args.fscale)),
                                     squeeze=False, sharex=True)
            for a, sc in enumerate(args.fscale):
                for b, tol in enumerate(args.tol):
                    mo = min_order(err_c[:, a], tol)
                    ax = axes[a, b]
                    for c in np.unique(cls):
                        ax.hist(mo[cls == c], bins=np.arange(0.5, args.kmax + 2), histtype="step", lw=1.8, label=c)
                    ax.set_title(f"fscale {sc}, tol {tol}", fontsize=9, loc="left")
                    ax.set_xticks(range(1, args.kmax + 2))
                    ax.set_xticklabels([str(k) for k in range(1, args.kmax + 1)] + [">"], fontsize=8)
            axes[0, 0].legend(fontsize=8, frameon=False)
            axes[-1, 0].set_xlabel("pole pairs needed")
            fig.suptitle(f"{name}: minimum pole pairs per layout", fontsize=10)
            fig.tight_layout()
            fig.savefig(out / f"{name}_order.png", dpi=150)
            plt.close(fig)

        tracks = sweep_tracks(list(sp.name))
        if tracks:
            a, tol = args.fscale.index(min(args.fscale)), sorted(args.tol)[len(args.tol) // 2]
            sc = args.fscale[a]
            mo = min_order(err_c[:, a], tol)
            res["sweep_min_order"] = {}
            print(f"  sweep, fscale {sc}, tol {tol}: minimum order along each track (steps -4..+4)")
            for (cut, prm), pts in sorted(tracks.items()):
                orders = [int(mo[i]) for _, i in pts]
                res["sweep_min_order"][f"c{cut}_{prm}"] = orders
                print(f"    c{cut} {prm:2s} " + " ".join(f"{o:2d}" for o in orders))
            if plt is not None:
                keys = sorted(tracks)
                cols = 4
                fig, axes = plt.subplots((len(keys) + cols - 1) // cols, cols, figsize=(3.2 * cols, 2.6 * ((len(keys) + cols - 1) // cols)),
                                         squeeze=False, sharey=True)
                for ax, key in zip(axes.flat, keys):
                    for step, i in tracks[key]:
                        K = min(int(mo[i]), args.kmax)
                        p, r, _ = fits[i, a, K]
                        w = PR.pole_weight(sp.f, p, r, sc) / 0.1
                        fp = p.imag * PR.F0 / 1e9
                        keep = (fp >= sp.f[0] / 1e9 - 0.2) & (fp <= sp.f[-1] / 1e9 + 0.2)
                        ax.scatter(np.full(keep.sum(), step), fp[keep], s=8 + 30 * np.minimum(w[keep], 1),
                                   c=np.where(w[keep] >= 0.5, "#1f4e79", "#9db4cc"))
                        ax.annotate(str(K), (step, sp.f[-1] / 1e9 + 0.25), fontsize=7, ha="center")
                    ax.set_title(f"cut {key[0]}, {key[1]}", fontsize=9, loc="left")
                    ax.axhspan(sp.f[0] / 1e9, sp.f[-1] / 1e9, color="#f2f2f2", zorder=0)
                for ax in axes.flat[len(keys):]:
                    ax.axis("off")
                for ax in axes[:, 0]:
                    ax.set_ylabel("pole frequency (GHz)")
                fig.suptitle(f"{name}: fitted poles along each sweep (fscale {sc}, tol {tol}; numbers: pairs used; "
                             "dark: poles that shape |S21|)", fontsize=9)
                fig.tight_layout()
                fig.savefig(out / f"{name}_sweep.png", dpi=150)
                plt.close(fig)
        summary[name] = res

    (out / "summary.json").write_text(json.dumps({"args": vars(args), "sets": summary}, indent=1))
    print(f"wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
