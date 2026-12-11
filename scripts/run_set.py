"""Simulate every layout of a set at production settings (dataset runs).

Each layout runs through run_layout.py on the GPU engine with --exact-endcriteria
and the given energy stop (default -50 dB), into <out>/<layout>/. Layouts already
done (sparams.npz present) are skipped, so an interrupted set resumes; a failed
run is logged and the set goes on. summary.csv is rewritten after every layout.

Usage:
  python scripts/run_set.py layouts/pilot --out runs/pilot \
      --openems-bin ~/opt/openEMS-hip/bin/openEMS
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from msyn import openems_model as M               # noqa: E402

PASSIVE_LIMIT = 1.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--openems-bin", required=True)
    ap.add_argument("--end-criteria", type=float, default=1e-5)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    max_steps = M.SimConfig().max_timesteps
    layouts = sorted(Path(args.layout_dir).glob("L*.json"))
    rows, t_start = [], time.perf_counter()
    for k, lay in enumerate(layouts):
        run_dir = out / lay.stem
        status = "reused"
        if not (run_dir / "sparams.npz").exists():
            run_dir.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(ROOT / "scripts/run_layout.py"), str(lay), "--out", str(run_dir),
                   "--engine", "gpu", "--exact-endcriteria", "--openems-bin", args.openems_bin,
                   "--end-criteria", str(args.end_criteria)]
            with open(run_dir / "run.log", "w") as log:
                status = "ok" if subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode == 0 \
                    else "failed"
        meta = json.loads(lay.read_text())
        row = {"layout": lay.stem, "class": meta.get("class"),
               "metal_fraction": round(meta["descriptors"]["metal_fraction"], 4), "status": status}
        if status != "failed":
            res = json.loads((run_dir / "result.json").read_text())
            m = re.search(r"Time for (\d+) iterations", (run_dir / "run.log").read_text()) \
                if (run_dir / "run.log").exists() else None
            steps = int(m.group(1)) if m else -1
            row.update(solve_s=round(res["t_solve_s"], 1), timesteps=steps,
                       capped=steps >= max_steps,
                       power_max=round(res["max_power_sum_2_4GHz"], 4),
                       passive=res["max_power_sum_2_4GHz"] <= PASSIVE_LIMIT)
        rows.append(row)
        el = time.perf_counter() - t_start
        print(f"[{k + 1}/{len(layouts)}] {el / 3600:.2f} h " + " ".join(f"{a}={b}" for a, b in row.items()),
              flush=True)
        fields = list(dict.fromkeys(key for r in rows for key in r))
        with open(out / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    bad = [r["layout"] for r in rows if r["status"] == "failed" or not r.get("passive", True) or r.get("capped")]
    print(f"done: {len(rows)} layouts, {len(bad)} failed, capped or not passive: {bad}")


if __name__ == "__main__":
    main()
