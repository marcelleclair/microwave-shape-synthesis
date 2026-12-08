"""Simulate one layout in openEMS and save S11/S21, a plot and run statistics.

Usage: python scripts/run_layout.py layouts/m1_example.json --out runs/m1_example [--threads N]
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msyn import layout as L                      # noqa: E402
from msyn import openems_model as M               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=0, help="0 = all")
    ap.add_argument("--engine", default=None)
    ap.add_argument("--end-criteria", type=float, default=None)
    ap.add_argument("--openems-bin", default=None,
                    help="run this openEMS executable on the written XML instead of the "
                         "Python bindings (e.g. a build with GPU backends)")
    ap.add_argument("--exact-endcriteria", action="store_true",
                    help="check the energy stop every Nyquist interval for the whole run, "
                         "so repeated runs stop at the same timestep")
    ap.add_argument("--mesh", choices=["uniform", "adaptive"], default="uniform")
    ap.add_argument("--pitch", type=float, default=None,
                    help="uniform mesh spacing in mm (default 0.25, the layout grid)")
    ap.add_argument("--max-timesteps", type=int, default=None)
    ap.add_argument("--tan-delta", type=float, default=None,
                    help="substrate loss tangent at 3 GHz (default 0.0037; 0 = lossless)")
    ap.add_argument("--feed-edge", type=float, default=None,
                    help="move the grid lines at y = +-0.5 mm to +-this value")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sim_path = out / "sim"

    cfg = M.SimConfig()
    if args.end_criteria:
        cfg.end_criteria = args.end_criteria
    if args.feed_edge is not None:
        cfg.feed_edge = args.feed_edge
    cfg.mesh = args.mesh
    if args.tan_delta is not None:
        cfg.tan_delta = args.tan_delta
    if args.pitch:
        cfg.pitch = args.pitch
    if args.max_timesteps:
        cfg.max_timesteps = args.max_timesteps
    if args.layout == "through":                   # bare 50-ohm line across the area
        mask = np.zeros((L.N, L.N), dtype=np.uint8)
        mask[L.N // 2 - cfg.feed_halfwidth_px:L.N // 2 + cfg.feed_halfwidth_px] = 1
    else:
        mask = L.rasterize(L.load_layout(args.layout))
    desc = L.descriptors(mask, cfg.feed_halfwidth_px)

    t0 = time.perf_counter()
    fdtd, csx, ports, info = M.build(mask, str(sim_path), cfg)
    kw = {"verbose": 1, "dump_statistics": True}
    if args.threads:
        kw.update(numThreads=args.threads, engine="multithreaded")
    if args.engine:
        kw["engine"] = args.engine
    if args.exact_endcriteria:
        kw["exact_endcriteria"] = True
    t1 = time.perf_counter()
    if args.openems_bin:
        sim_path.mkdir(parents=True, exist_ok=True)
        for old in sim_path.iterdir():
            old.unlink() if old.is_file() else None
        fdtd.Write2XML(str(sim_path / "model.xml"))
        cmd = [args.openems_bin, "model.xml", "--verbose=1", "--dump-statistics"]
        if args.engine:
            cmd.append(f"--engine={args.engine}")
        if args.exact_endcriteria:
            cmd.append("--exact-endcriteria")
        if args.threads:
            cmd += ["--engine=multithreaded", f"--numThreads={args.threads}"]
        subprocess.run(cmd, cwd=sim_path, check=True)
    else:
        fdtd.Run(str(sim_path), cleanup=True, **kw)
    t2 = time.perf_counter()
    f, s11, s21, z_line = M.s_params(ports, str(sim_path), cfg, info["port_len_mm"])
    t3 = time.perf_counter()

    stats = {}
    stats_file = sim_path / "openEMS_stats.txt"
    if stats_file.exists():
        stats["openems_stats"] = stats_file.read_text()
    band = (f >= cfg.f_start - 1) & (f <= cfg.f_stop + 1)
    pwr = np.abs(s11) ** 2 + np.abs(s21) ** 2
    result = {
        "layout": args.layout,
        "descriptors": desc,
        **info,
        "threads": args.threads or "all",
        "feed_edge": cfg.feed_edge,
        "engine": args.engine or ("multithreaded" if args.threads else "fastest"),
        "end_criteria": cfg.end_criteria,
        "exact_endcriteria": args.exact_endcriteria,
        "t_build_s": t1 - t0,
        "t_solve_s": t2 - t1,
        "t_post_s": t3 - t2,
        "peak_rss_mb": max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1024,
        "openems_bin": args.openems_bin,
        "z_line_ohm_2_4GHz": [float(np.real(z_line[band]).min()), float(np.real(z_line[band]).max())],
        "max_power_sum_2_4GHz": float(pwr[band].max()),
        **stats,
    }
    np.savez(out / "sparams.npz", f=f, s11=s11, s21=s21, z_line=z_line, mask=mask)
    (out / "result.json").write_text(json.dumps(result, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].imshow(mask, origin="lower", cmap="Greys", extent=[-15, 15, -15, 15])
    ax[0].set_title("Metal (black) on the 0.25 mm grid")
    ax[0].set_xlabel("x (mm)"); ax[0].set_ylabel("y (mm)")
    ax[1].plot(f / 1e9, 20 * np.log10(np.abs(s11)), label="|S11|")
    ax[1].plot(f / 1e9, 20 * np.log10(np.abs(s21)), label="|S21|")
    ax[1].axvspan(cfg.f_start / 1e9, cfg.f_stop / 1e9, color="0.92", zorder=0)
    ax[1].set_xlabel("Frequency (GHz)"); ax[1].set_ylabel("dB"); ax[1].grid(alpha=0.3)
    ax[1].legend(); ax[1].set_title("S-parameters, planes at the design-area edges")
    fig.tight_layout()
    fig.savefig(out / "sparams.png", dpi=120)

    print(json.dumps({k: v for k, v in result.items() if k != "openems_stats"}, indent=2))


if __name__ == "__main__":
    main()
