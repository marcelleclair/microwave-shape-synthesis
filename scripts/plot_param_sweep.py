"""|S21| plots of a parameter sweep from make_param_sweep.py: one figure per parameter of
each cut, with a to-scale drawing of the layout and the cut at every value on the left.

Usage: python scripts/plot_param_sweep.py layouts/four_cut_sweep runs/four_cut_sweep
Writes s21_<param>.png (one cut) or s21_c<cut>_<param>.png into the run folder.
With several cuts, s21_grid.png tiles all figures (a row per cut, a column per parameter).
--layout-only draws just the base layout (base.png), before any simulation.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
from matplotlib.patches import Rectangle                 # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]      # decreases, small to large step
RED = ["#f2a09f", "#e34948", "#a82a2a", "#5e1414"]       # increases
METAL = "#e3d3b8"
NAMES = {"cx": "centre x (along the line between the ports)", "cy": "centre y (across the line)",
         "w": "width w (along x)", "h": "height h (along y)"}


def line_style(k):
    """Line style of step k, shared by the curves and the cut outlines."""
    if k == 0:
        return dict(color=INK, lw=2.6, zorder=3)
    if k > 0:
        return dict(color=RED[k - 1], lw=1.9, zorder=2)
    return dict(color=BLUE[-k - 1], lw=1.9, ls=(0, (4, 2.5)), zorder=4)


def draw_layout(ax, base, i=None, p=None, step=0.0, ks=()):
    """Top view: metal, feeds and base cuts, plus cut i outlined at every step of p."""
    ax.add_patch(Rectangle((-15, -15), 30, 30, fc=METAL, ec="none"))
    for x in (-19, 15):
        ax.add_patch(Rectangle((x, -0.5), 4, 1, fc=METAL, ec="none"))
    ax.text(-17.2, 1.1, "Port 1", ha="center", color=INK2, fontsize=8.5)
    ax.text(17.2, 1.1, "Port 2", ha="center", color=INK2, fontsize=8.5)
    for j, c in enumerate(base):
        ax.add_patch(Rectangle((c["cx"] - c["w"] / 2, c["cy"] - c["h"] / 2), c["w"], c["h"], fc="white", ec="none"))
        if j != i:
            ax.text(c["cx"], c["cy"], f"Cut {j + 1}", ha="center", va="center", color=INK2, fontsize=9, zorder=1.5)
    for k in ks:
        c = {**base[i], p: base[i][p] + k * step}
        x0, x1 = c["cx"] - c["w"] / 2, c["cx"] + c["w"] / 2
        y0, y1 = c["cy"] - c["h"] / 2, c["cy"] + c["h"] / 2
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], solid_joinstyle="miter",
                **{**line_style(k), "lw": 2.2 if k == 0 else 1.5})
    if p:
        x, y = base[i]["cx"], base[i]["cy"]
        half = min(4.5, 0.4 * min(base[i]["w"], base[i]["h"]))
        d = (half, 0) if p in ("cx", "w") else (0, half)
        ax.annotate("", (x + d[0], y + d[1]), (x - d[0], y - d[1]), zorder=5,
                    arrowprops=dict(arrowstyle="<->", color=INK, lw=1.3, shrinkA=0, shrinkB=0))
        at = dict(xy=(x, y + 0.6), ha="center", va="bottom") if d[0] else \
            dict(xy=(x + 0.6, y), ha="left", va="center")
        ax.annotate(p, color=INK, fontsize=11, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85), **at)
    ax.annotate("", (15, -17), (-15, -17), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9,
                                                           shrinkA=0, shrinkB=0))
    ax.text(0, -18.9, "30 mm", ha="center", color=INK2, fontsize=8.5)
    ax.set(xlim=(-20, 20), ylim=(-19.5, 15.5), aspect="equal")
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout_dir")
    ap.add_argument("run_dir")
    ap.add_argument("--layout-only", action="store_true")
    ap.add_argument("--floor", type=float, help="lower |S21| axis limit, dB (default: fits the data)")
    args = ap.parse_args()
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    metas = {m["name"]: m for m in (json.loads(f.read_text()) for f in Path(args.layout_dir).glob("L*.json"))}
    base, step = metas["L_base"]["cuts"], metas["L_base"]["step_mm"]
    many = len(base) > 1

    if args.layout_only:
        fig, ax = plt.subplots(figsize=(5.5, 5), dpi=160)
        draw_layout(ax, base)
        fig.savefig(run / "base.png", bbox_inches="tight")
        return

    curves, groups = {}, {}
    for name, m in metas.items():
        z = np.load(run / name / "sparams.npz")
        band = (z["f"] >= 2e9 - 1) & (z["f"] <= 4e9 + 1)
        curves[name] = (z["f"][band] / 1e9, 20 * np.log10(np.abs(z["s21"][band])))
        if m["step"]:
            groups.setdefault((m["cut"], m["param"]), {0: "L_base"})[m["step"]] = name
    low = min(y.min() for _, y in curves.values())
    lo = args.floor if args.floor is not None else 5 * np.floor(low / 5)

    for (i, p), steps in sorted(groups.items()):
        fig, (ax0, ax) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160, width_ratios=(1, 1.75))
        draw_layout(ax0, base, i, p, step, sorted(steps))
        ax0.set_title("Layout, top view", loc="left", color=INK, fontsize=13, pad=24)
        ax0.text(0, 1.025, "Tan: metal. Outlines: the cut at each value, coloured as the curves",
                 transform=ax0.transAxes, color=INK2, fontsize=9.5)
        for k in sorted(steps):
            m = metas[steps[k]]
            note = " (base)" if k == 0 else "" if m["class"] == "connected" else " (ports not joined)"
            ax.plot(*curves[steps[k]], label=f"{base[i][p] + k * step:g} mm{note}", **line_style(k))
        fixed = ", ".join(f"{q} = {v:g}" for q, v in base[i].items() if q != p)
        title = f"cut {i + 1}'s {NAMES[p]}" if many else NAMES[p]
        ax.set_title(f"|S21| as {title} varies", loc="left", color=INK, fontsize=13, pad=24)
        sub = (f"{len(base)} rectangular cuts in the 30 × 30 mm area; cut {i + 1} fixed at {fixed} mm; others unchanged"
               if many else f"One rectangular cut in the 30 × 30 mm area; fixed: {fixed} mm")
        ax.text(0, 1.025, sub, transform=ax.transAxes, color=INK2, fontsize=9.5)
        ax.set(xlim=(2, 4), ylim=(lo, 1), xlabel="Frequency (GHz)", ylabel="|S21| (dB)")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, length=0)
        ax.xaxis.label.set_color(INK2)
        ax.yaxis.label.set_color(INK2)
        for s in ax.spines:
            ax.spines[s].set_visible(s == "bottom")
        ax.spines["bottom"].set_color(AXIS)
        ax.legend(title=p, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
                  labelcolor=INK2, handlelength=3, reverse=True)
        fig.tight_layout()
        fig.savefig(run / (f"s21_c{i + 1}_{p}.png" if many else f"s21_{p}.png"))
        plt.close(fig)
    if many:                                              # all figures in one: a row per cut, a column per parameter
        rows = [np.hstack([plt.imread(run / f"s21_c{i + 1}_{p}.png") for p in NAMES]) for i in range(len(base))]
        plt.imsave(run / "s21_grid.png", np.vstack(rows))
    print(f"{len(groups)} figures in {run}; lowest |S21| {low:.1f} dB, axis floor {lo:g} dB")


if __name__ == "__main__":
    main()
