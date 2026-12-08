"""Measure how long each layout of a set rings, and how much that matters for S.

For every layout: simulate (GPU engine, -40 dB stop with --exact-endcriteria,
timestep cap), then recompute S11/S21 from the port signals truncated at a
fraction of the run (default 75%). A layout whose fields have died out gives
nearly the same S; one still ringing does not. The truncation change is a lower
bound on the error of stopping where the run stopped.

Usage:
  python scripts/ringdown_study.py layouts/ringdown_study --out runs/ringdown_study \
      --openems-bin ~/opt/openEMS-hip/bin/openEMS
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from msyn import layout as L                      # noqa: E402
from msyn import openems_model as M               # noqa: E402


EXC_LEN_S = 9.55e-10      # Gaussian pulse length for f0 = fc = 3 GHz (openEMS log)


def truncated_sparams(mask, sim_path: Path, frac: float, cfg: M.SimConfig):
    """S11, S21 from the probe signals cut off at frac of the simulated time.

    The cut is never earlier than twice the excitation pulse, so the pulse
    itself is never truncated; a run shorter than that is left whole.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = sorted(sim_path.glob("port_*"))
        parsed = []
        for f in files:
            lines = f.read_text().splitlines()
            head = [ln for ln in lines if ln.startswith("%")]
            parsed.append((f.name, head, np.loadtxt([ln for ln in lines if not ln.startswith("%")])))
        # voltage and current probes sit half a timestep apart: cut all to the same sample count
        n_all = min(len(data) for _, _, data in parsed)
        t = parsed[0][2][:n_all, 0]
        t_cut = min(t[-1], max(frac * t[-1], 2 * EXC_LEN_S))
        n_keep = int(np.searchsorted(t, t_cut, side="right"))
        for name, head, data in parsed:
            np.savetxt(tmp / name, data[:n_keep], header="\n".join(h.lstrip("% ") for h in head),
                       comments="% ")
        fdtd, csx, ports, info = M.build(mask, str(tmp / "unused"), cfg)   # keep fdtd/csx alive
        f, s11, s21, _ = M.s_params(ports, str(tmp), cfg, info["port_len_mm"])
    return f, s11, s21


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--openems-bin", required=True)
    ap.add_argument("--max-timesteps", type=int, default=400_000)
    ap.add_argument("--trunc", type=float, default=0.75)
    ap.add_argument("--end-criteria", type=float, default=1e-4)
    ap.add_argument("--tan-delta", type=float, default=None, help="passed to run_layout.py")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    layouts = sorted(Path(args.layout_dir).glob("L*.json"))
    for k, lay in enumerate(layouts):
        run_dir = out / lay.stem
        if not (run_dir / "sparams.npz").exists():
            cmd = [sys.executable, str(ROOT / "scripts/run_layout.py"), str(lay), "--out", str(run_dir),
                   "--engine", "gpu", "--exact-endcriteria", "--openems-bin", args.openems_bin,
                   "--max-timesteps", str(args.max_timesteps), "--end-criteria", str(args.end_criteria)]
            if args.tan_delta is not None:
                cmd += ["--tan-delta", str(args.tan_delta)]
            t0 = time.perf_counter()
            with open(out / f"{lay.stem}.log", "w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            wall = time.perf_counter() - t0
        else:
            wall = float("nan")
        res = json.loads((run_dir / "result.json").read_text())
        log_text = (out / f"{lay.stem}.log").read_text() if (out / f"{lay.stem}.log").exists() else ""
        m = re.search(r"Time for (\d+) iterations", log_text)
        steps = int(m.group(1)) if m else -1

        d = np.load(run_dir / "sparams.npz")
        f, s11, s21, mask = d["f"], d["s11"], d["s21"], d["mask"]
        band = (f >= 2e9 - 1) & (f <= 4e9 + 1)
        cfg = M.SimConfig()
        _, t11, t21 = truncated_sparams(mask, run_dir / "sim", args.trunc, cfg)
        diff = np.maximum(np.abs(s11 - t11), np.abs(s21 - t21))[band]
        pwr = (np.abs(s11) ** 2 + np.abs(s21) ** 2)[band]
        desc = res["descriptors"]
        row = {
            "layout": lay.stem,
            "n_cuts": len(json.loads(lay.read_text())["cuts"]),
            "metal_fraction": round(desc["metal_fraction"], 4),
            "port_connected": desc["port_connected"],
            "n_islands": desc["n_islands"],
            "tan_delta": res.get("tan_delta", 0.0),
            "end_criteria": res["end_criteria"],
            "timesteps": steps,
            "capped": steps >= args.max_timesteps,
            "solve_s": round(res["t_solve_s"], 1),
            "wall_s": round(wall, 1),
            "trunc_max": round(float(diff.max()), 4),
            "trunc_mean": round(float(diff.mean()), 5),
            "trunc_worst_GHz": round(float(f[band][diff.argmax()] / 1e9), 3),
            "power_max": round(float(pwr.max()), 4),
        }
        rows.append(row)
        print(f"[{k + 1}/{len(layouts)}] " + " ".join(f"{a}={b}" for a, b in row.items()), flush=True)

    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
