"""Plot predicted vs simulated |S21| of a train_s21db.py run on validation layouts.

Picks n layouts of one class at even steps of the error ranking (best to worst), so the
panels show the spread rather than chosen examples, and draws each with its metal mask. For a --poles run the curve is the one its predicted poles give, and
the poles that matter (weight >= 0.5, as in training) are marked: predicted ones in the surrogate's
colour, those fitted to the openEMS S21 in black.

Run with the PyTorch venv:
  ~/pytorch/.venv/bin/python scripts/plot_s21db_pred.py runs/surrogate/c2_map_s0 --data data/two_cut.h5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

import sys                        # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surrogate import poles as PR  # noqa: E402

INK, INK2, GRID, PRED = "#191919", "#666666", "#e6e6e6", "#257de0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", required=True)
    ap.add_argument("--cls", default="connected")
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--out", default=None, help="default: <run>/val_pred_<cls>.png")
    args = ap.parse_args()

    d = np.load(Path(args.run) / "val_pred.npz")
    with h5py.File(args.data, "r") as h:
        names = [n.decode() if isinstance(n, bytes) else n for n in h["name"][:]]
        row = {n: i for i, n in enumerate(names)}
        idx = [row[str(n)] for n in d["name"]]
        cls = np.array([c.decode() if isinstance(c, bytes) else c for c in h["meta/class"][:]])[idx]
        f_all = h.attrs["f_hz"]
        S21 = h["S"][:, :, 1][idx][:, np.searchsorted(f_all, d["f"])]
        masks = np.unpackbits(h["mask"][:], axis=1)[:, :120 * 120].reshape(-1, 120, 120)[idx]
    f = d["f"] / 1e9
    sel = np.flatnonzero(cls == args.cls)
    err = np.abs(d["pred"][sel] - d["true"][sel]).mean(1)
    order = sel[np.argsort(err)]
    n = args.rows * args.cols
    pick = order[np.round(np.linspace(0, len(order) - 1, n)).astype(int)]

    poles = "raw" in d.files
    if poles:
        exist = bool(d["exist"]) if "exist" in d.files else False
        scale = float(d["fscale"]) if "fscale" in d.files else 1.0
        K = int(d["n_poles"]) if "n_poles" in d.files else (d["raw"].shape[1] - 1) // 4

        def marked(p, r):                                  # pole frequencies (GHz) that matter, in band
            w = PR.pole_weight(d["f"], p, r, scale) / 0.1
            fp = p.imag * PR.F0 / 1e9
            return fp[(w >= 0.5) & (fp >= f[0]) & (fp <= f[-1])]

    fig, axes = plt.subplots(args.rows, args.cols, figsize=(3.2 * args.cols, 3.1 * args.rows),
                             sharex=True, sharey=True)
    for k, (ax, i) in enumerate(zip(axes.flat, pick)):
        e = np.abs(d["pred"][i] - d["true"][i]).mean()
        ax.plot(f, d["true"][i], color=INK, lw=2, label="openEMS")
        ax.plot(f, d["pred"][i], color=PRED, lw=2, label="surrogate (from its poles)" if poles else "surrogate")
        if poles:
            p_pred, r_pred, _, e_pred = PR.unpack(d["raw"][i], K, exist)
            r_pred = r_pred * e_pred                       # a slot switched off contributes nothing
            if exist:
                p_true, r_true = PR.fit_min_order(d["f"], S21[i], K, float(d["pole_tol"]), scale)[:2]
            else:
                p_true, r_true, _ = PR.vector_fit(d["f"], S21[i], K, scale=scale)
            for fp, c, y, lab in ((marked(p_true, r_true), INK, 0.97, "openEMS poles (fitted)"),
                                  (marked(p_pred, r_pred), PRED, 0.90, "predicted poles")):
                for x in fp:
                    ax.axvline(x, color=c, lw=0.8, ls=(0, (2, 2)), alpha=0.6, zorder=0)
                ax.plot(fp, np.full(len(fp), y), "v", ms=6, color=c, transform=ax.get_xaxis_transform(),
                        clip_on=False, label=lab)
        ax.set_ylim(-41, 1)
        ax.set_xlim(f[0], f[-1])
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        rank = round(100 * k / (n - 1))
        where = "best" if k == 0 else "worst" if k == n - 1 else f"{rank}th percentile"
        ax.set_title(f"{d['name'][i]}  error {e:.1f} dB\n{where}", fontsize=9, color=INK, loc="left")
        ins = ax.inset_axes([0.74, 1.03, 0.26, 0.42])         # above the plot, right of the title
        ins.imshow(masks[i], origin="lower", cmap="Greys", vmin=-0.4, vmax=1.4, interpolation="nearest")
        ins.plot([-6, 0], [60, 60], color="#b07a00", lw=1.5, clip_on=False)
        ins.plot([119, 125], [60, 60], color="#b07a00", lw=1.5, clip_on=False)
        ins.set_xticks([]); ins.set_yticks([])
        for s in ins.spines.values():
            s.set_color(INK2); s.set_linewidth(0.5)
    for ax in axes[-1]:
        ax.set_xlabel("Frequency (GHz)", fontsize=9, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("|S21| (dB)", fontsize=9, color=INK2)
    leg = {}
    for ax in axes.flat:                                   # every label, even if the first panel lacks one
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            leg.setdefault(ll, hh)
    fig.legend(leg.values(), leg.keys(), loc="upper left", bbox_to_anchor=(0.005, 0.968), ncol=len(leg),
               frameon=False, fontsize=9)
    mean = np.abs(d["pred"][sel] - d["true"][sel]).mean()
    fig.suptitle(f"{Path(args.run).name}: predicted vs simulated |S21|, {args.cls} validation layouts "
                 f"({len(sel)}, mean error {mean:.2f} dB), picked at even steps of the error ranking",
                 x=0.01, ha="left", fontsize=10, color=INK)
    note = (" Markers: poles that shape the curve (in band, peak contribution >= 0.05 in |S21|)." if poles else "")
    fig.text(0.01, 0.005, "Floored at -40 dB. Thumbnails: metal (dark) in the 30 x 30 mm area, feeds (orange) left and right." + note,
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95), h_pad=2.5)
    out = Path(args.out or Path(args.run) / f"val_pred_{args.cls}.png")
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
