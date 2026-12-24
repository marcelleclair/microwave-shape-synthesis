"""Pack a simulated layout set into one HDF5 file (the plan's storage format).

Datasets, one row per layout, in layout-name order:
  name        str            layout name (L00000, ...)
  rects       float32 (n,12,4)  cuts as cx, cy, w, h in mm, zero-padded
  n_rects     uint8  (n,)    number of cuts
  mask        uint8  (n,1800)  120 x 120 metal mask, np.packbits of mask[iy, ix] row-major
  S           complex64 (n,301,2)  S11, S21 on the post-processing grid (attrs f_hz)
  meta/*      one 1-D dataset per field: generator seed, metal fraction, class,
              port gap (width; length / width), corner-joined flag, island count, solve time, timesteps, final energy (dB),
              power-sum maximum, passive and capped flags
File attributes: f_hz, solver version, end criteria, settings, and a SHA-256 of the
simulation code (msyn/*.py and scripts/run_layout.py) at pack time with the git commit.

Only runs that finished are packed; failed ones are listed in attrs["missing"].
Training code should filter on meta/passive and meta/capped.

Usage:
  python scripts/pack_hdf5.py layouts/pilot runs/pilot --out data/pilot.h5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from msyn import layout as L                      # noqa: E402
from msyn import openems_model as M               # noqa: E402

MAX_RECTS = 12
PASSIVE_LIMIT = 1.01
CODE_FILES = sorted((ROOT / "msyn").glob("*.py")) + [ROOT / "scripts/run_layout.py"]


def code_hash() -> str:
    h = hashlib.sha256()
    for p in CODE_FILES:
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def parse_log(text: str) -> dict:
    steps = re.search(r"Time for (\d+) iterations", text)
    final = re.search(r"end-criteria of .*? reached after \d+ timesteps \((-?[\d.]+)dB\)", text)
    energies = re.findall(r"Energy: ~\S+ \((-?[\d.]+)dB\)", text)
    version = re.search(r"openEMS 64bit -- version (\S+)", text)
    return {
        "timesteps": int(steps.group(1)) if steps else -1,
        "final_energy_db": float(final.group(1)) if final else (float(energies[-1]) if energies else np.nan),
        "end_reached": bool(final),
        "version": version.group(1) if version else "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout_dir")
    ap.add_argument("run_dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    report = json.loads((Path(args.layout_dir) / "report.json").read_text())
    rows, missing, versions, f_ref, settings = [], [], set(), None, None
    for lay in sorted(Path(args.layout_dir).glob("L*.json")):
        run = Path(args.run_dir) / lay.stem
        if not (run / "sparams.npz").exists():
            missing.append(lay.stem)
            continue
        meta = json.loads(lay.read_text())
        res = json.loads((run / "result.json").read_text())
        sp = np.load(run / "sparams.npz")
        if f_ref is None:
            f_ref = sp["f"]
            settings = {k: res[k] for k in ("mesh", "pitch_mm", "tan_delta", "feed_edge", "end_criteria",
                                            "exact_endcriteria", "engine", "port_len_mm")}
        assert np.array_equal(sp["f"], f_ref), lay.stem
        log = parse_log((run / "run.log").read_text()) if (run / "run.log").exists() else parse_log("")
        versions.add(log["version"])
        cuts = np.array([[c["cx"], c["cy"], c["w"], c["h"]] for c in meta["cuts"]], dtype=np.float32)
        rects = np.zeros((MAX_RECTS, 4), np.float32)
        rects[:len(cuts)] = cuts
        d = meta["descriptors"]
        rows.append({
            "name": lay.stem, "rects": rects, "n_rects": len(cuts),
            "mask": np.packbits(sp["mask"].astype(bool).ravel()),
            "S": np.stack([sp["s11"], sp["s21"]], axis=1).astype(np.complex64),
            "seed": report["seed"],
            "metal_fraction": d["metal_fraction"],
            "class": meta.get("class", ""),
            "port_gap_mm": np.nan if d.get("port_gap_mm") is None else d["port_gap_mm"],
            "port_gap_lw": L.port_gap_lw(sp["mask"].astype(np.uint8)),
            "corner_joined": L.corner_contacts(sp["mask"].astype(np.uint8))[1],
            "n_islands": d["n_islands"],
            "solve_s": res["t_solve_s"],
            "timesteps": log["timesteps"],
            "final_energy_db": log["final_energy_db"],
            "power_max": res["max_power_sum_2_4GHz"],
            "passive": res["max_power_sum_2_4GHz"] <= PASSIVE_LIMIT,
            "capped": log["timesteps"] >= M.SimConfig().max_timesteps or not log["end_reached"],
        })
    if not rows:
        sys.exit("no finished runs")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = ""
    str_dt = h5py.string_dtype()
    with h5py.File(out, "w") as h:
        h["name"] = np.array([r["name"] for r in rows], dtype=object).astype(str_dt)
        h["rects"] = np.stack([r["rects"] for r in rows])
        h["n_rects"] = np.array([r["n_rects"] for r in rows], np.uint8)
        h.create_dataset("mask", data=np.stack([r["mask"] for r in rows]), compression="gzip")
        h["S"] = np.stack([r["S"] for r in rows])
        h["S"].attrs["f_hz"] = f_ref
        h["S"].attrs["columns"] = "S11, S21; reference planes at x = +-15 mm, 50 ohm"
        g = h.create_group("meta")
        for k in ("seed", "n_islands", "timesteps"):
            g[k] = np.array([r[k] for r in rows], np.int64)
        for k in ("metal_fraction", "port_gap_mm", "port_gap_lw", "solve_s", "final_energy_db", "power_max"):
            g[k] = np.array([r[k] for r in rows], np.float64)
        for k in ("passive", "capped", "corner_joined"):
            g[k] = np.array([r[k] for r in rows], bool)
        g["class"] = np.array([r["class"] for r in rows], dtype=object).astype(str_dt)
        h.attrs["f_hz"] = f_ref
        h.attrs["solver_version"] = ", ".join(sorted(versions))
        h.attrs["settings"] = json.dumps(settings)
        h.attrs["generator"] = json.dumps(report.get("settings", {}))
        h.attrs["code_sha256"] = code_hash()
        h.attrs["git_commit"] = commit
        h.attrs["missing"] = json.dumps(missing)
    n_bad = sum((not r["passive"]) or r["capped"] for r in rows)
    print(f"{out}: {len(rows)} layouts packed, {len(missing)} missing, {n_bad} not passive or capped, "
          f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
