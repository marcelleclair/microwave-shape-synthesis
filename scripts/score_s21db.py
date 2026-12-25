#!/usr/bin/env python
"""Score saved train_s21db.py runs on a packed set, next to the bare cavity curve (PyTorch venv).

    score_s21db.py data/test.h5 --group pole=runs/a_s0,runs/a_s1 --group direct=runs/b_s0,runs/b_s1

Each group is one setup trained with several seeds: it is scored as the mean of its members' errors and
as one model, the average of their dB curves. Corner-joined layouts are left out. Prints the mean |error| of
|S21| in dB (floored at -40 dB) per class, and paired bootstrap intervals over layouts of the averaged models
against the bare curve and against each other. Only for CNN runs with --port-cavity.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from surrogate import data as D                   # noqa: E402
from surrogate import physics as P                # noqa: E402
from surrogate import poles as PR                 # noqa: E402
from surrogate.model import CNNA                  # noqa: E402
from train_surrogate import predict               # noqa: E402

FLOOR = -40.0


def run_curves(run, split, dev):
    """(n, F) predicted |S21| in dB of one run, floored, rebuilt from its checkpoint's settings."""
    ck = torch.load(Path(run) / "model.pt", map_location=dev, weights_only=False)
    a = ck["args"]
    assert a["arch"] == "A" and a["target"] == "db" and a["port_cavity"], run
    assert np.allclose(ck["f_hz"], split.f), run
    correct, K, F = a.get("correct"), a["poles"], len(split.f)
    assert not K or correct == "poles", "plain pole heads are not supported"
    cav = [(a["cavity_eps"], q) for q in (a["cavity_q"], a["cavity_q2"]) if q is not None] if a["cavity"] else None
    n_f = 4 * K + 1 if K else F
    net = CNNA(n_freq=n_f, in_ch=3 + D.N_CONN * a["conn"] + a["gap_lw"] + 2 * a["feed_map"]
               + sum(P.GROUPS[g] for g in a["phys"]), n_out=1,
               n_extra=(F + 1) * (len(cav or ()) + 1) + (n_f if K else 0),
               widths=tuple(round(w * a["width"]) for w in (32, 64, 128, 256, 256)))
    if correct == "poles":
        net = PR.PoleCorrection(net, split.f, a.get("residue_gain", 1.0))
    elif correct == "db":
        net = PR.CurveCorrection(net)
    net.to(dev).load_state_dict(ck["model"])
    batcher = D.Batcher(split, dev, conn=a["conn"], feed_map=a["feed_map"], phys=tuple(a["phys"]), cavity=cav,
                        gap_lw=a["gap_lw"], port_cavity=a["port_cavity"], port_poles=K)
    out = predict(net, batcher)[:, 0]
    return np.clip(PR.hard_db(out) if K else out * 10 - 20, FLOOR, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--group", action="append", required=True, help="name=run,run,...")
    ap.add_argument("--names", default=None, help="npz whose 'name' array picks the layouts (a val_pred.npz)")
    ap.add_argument("--out", default=None, help="write the scores (json) and the curves (npz) to this path stem")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    s = D.load(args.data)
    n0 = len(s)
    keep = ~s.meta["corner_joined"].astype(bool)
    if args.names:
        keep &= np.isin(s.name, np.load(args.names)["name"])
    s = s.subset(np.flatnonzero(keep))
    print(f"{n0} usable layouts, {len(s)} scored")
    true = np.maximum(20 * np.log10(np.hypot(s.y[:, 2], s.y[:, 3]) + 1e-12), FLOOR)
    err = lambda p: np.abs(p - true).mean(1)
    curves = {"bare": np.maximum(P.port_features(s.mask, s.f)[:, :-1] * 40, FLOOR)}
    E, seeds = {"bare": err(curves["bare"])}, {}
    for g in args.group:
        name, runs = g.split("=")
        m = np.stack([run_curves(r, s, torch.device(args.device)) for r in runs.split(",")])
        seeds[name] = np.stack([err(p) for p in m])
        curves[name] = m.mean(0)
        E[name] = err(curves[name])
    cls, lw = s.meta["class"], np.asarray(s.meta["port_gap_lw"])
    coupled = cls == "coupled"
    groups = {"all": np.ones(len(s), bool), "connected": cls == "connected", "strong": coupled & (lw >= 12),
              "weak": coupled & (lw < 12), "isolated": cls == "isolated"}
    rng, res = np.random.default_rng(0), {}
    for g, m in groups.items():
        if not m.any():
            continue
        r = res[g] = {"n": int(m.sum()), "mae": {k: float(e[m].mean()) for k, e in E.items()},
                      "seeds": {k: e[:, m].mean(1).tolist() for k, e in seeds.items()}, "diff": {}}
        print(f"{g} (n = {r['n']})")
        for k, v in r["mae"].items():
            q = r["seeds"].get(k)
            print(f"  {k:10s} {v:.2f} dB" + (f"   single seeds {np.mean(q):.2f} ({', '.join(f'{x:.2f}' for x in q)})" if q else ""))
        for a, b in itertools.combinations(E, 2):
            d = (E[b] - E[a])[m]
            lo, hi = np.percentile(rng.choice(d, (4000, len(d))).mean(1), [2.5, 97.5])
            r["diff"][f"{b} - {a}"] = [float(d.mean()), float(lo), float(hi)]
            print(f"    {b} - {a}: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}], better on {np.mean(d < 0):.0%}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out + ".json").write_text(json.dumps({"args": vars(args), "scores": res}, indent=2))
        np.savez(args.out + ".npz", name=s.name, f=s.f, true=true, **curves)


if __name__ == "__main__":
    main()
