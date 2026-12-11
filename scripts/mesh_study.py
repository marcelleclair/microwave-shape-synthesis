"""Mesh convergence: each layout of a set on the production mesh and on a finer reference.

For every layout: simulate on the uniform 0.25 mm mesh (production settings) and on
a 0.125 mm mesh (feed edge at +-0.5 mm, which gives 50 ohm there), both on the GPU
engine with --exact-endcriteria and the same energy stop, so each run is rung down
to the same level. The difference of complex S11 and S21 in 2 to 4 GHz is the mesh
part of the label noise floor.

Runs already done (sparams.npz present) are reused, so an interrupted study resumes.

Usage:
  python scripts/mesh_study.py layouts/mesh_study --out runs/mesh_study \
      --openems-bin ~/opt/openEMS-hip/bin/openEMS --end-criteria 1e-5
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

MESHES = {
    "coarse": [],                                          # 0.25 mm, feed edge 0.47 mm
    "fine": ["--pitch", "0.125", "--feed-edge", "0.5"],
}


def run(lay: Path, run_dir: Path, extra: list[str], args) -> float:
    """Simulate one layout unless already done; returns the wall time (nan if reused)."""
    if (run_dir / "sparams.npz").exists():
        return float("nan")
    cmd = [sys.executable, str(ROOT / "scripts/run_layout.py"), str(lay), "--out", str(run_dir),
           "--engine", "gpu", "--exact-endcriteria", "--openems-bin", args.openems_bin,
           "--end-criteria", str(args.end_criteria), *extra]
    t0 = time.perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "run.log", "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--openems-bin", required=True)
    ap.add_argument("--end-criteria", type=float, default=1e-5)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    layouts = sorted(Path(args.layout_dir).glob("L*.json"))
    rows = []
    for k, lay in enumerate(layouts):
        meta = json.loads(lay.read_text())
        res, sp = {}, {}
        for name, extra in MESHES.items():
            run_dir = out / lay.stem / name
            run(lay, run_dir, extra, args)
            res[name] = json.loads((run_dir / "result.json").read_text())
            sp[name] = np.load(run_dir / "sparams.npz")
        f = sp["coarse"]["f"]
        assert np.allclose(f, sp["fine"]["f"])
        band = (f >= 2e9 - 1) & (f <= 4e9 + 1)
        d11 = np.abs(sp["coarse"]["s11"] - sp["fine"]["s11"])[band]
        d21 = np.abs(sp["coarse"]["s21"] - sp["fine"]["s21"])[band]
        diff = np.maximum(d11, d21)
        desc = meta["descriptors"]
        row = {
            "layout": lay.stem,
            "class": meta.get("class"),
            "metal_fraction": round(desc["metal_fraction"], 4),
            "port_gap_mm": desc.get("port_gap_mm"),
            "n_cuts": len(meta["cuts"]),
            "solve_coarse_s": round(res["coarse"]["t_solve_s"], 1),
            "solve_fine_s": round(res["fine"]["t_solve_s"], 1),
            "diff_mean": round(float(diff.mean()), 5),
            "diff_p95": round(float(np.percentile(diff, 95)), 4),
            "diff_max": round(float(diff.max()), 4),
            "diff_max_GHz": round(float(f[band][diff.argmax()] / 1e9), 3),
            "d11_mean": round(float(d11.mean()), 5),
            "d21_mean": round(float(d21.mean()), 5),
            "power_max_coarse": round(res["coarse"]["max_power_sum_2_4GHz"], 4),
            "power_max_fine": round(res["fine"]["max_power_sum_2_4GHz"], 4),
            "z_line_fine_ohm": [round(v, 2) for v in res["fine"]["z_line_ohm_2_4GHz"]],
        }
        rows.append(row)
        print(f"[{k + 1}/{len(layouts)}] " + " ".join(f"{a}={b}" for a, b in row.items()), flush=True)

        with open(out / "summary.csv", "w", newline="") as fh:     # rewritten after every layout
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
