"""Train a surrogate for |S21| in dB only: option A's CNN with one output per frequency.

A simpler goal than train_surrogate.py: no phase, no S11. Targets are floored at --floor
(-40 dB), and the loss is a smooth L1 on dB. Both flips keep S21, so both give full samples.
The layout split is the same as train_surrogate.py's, so runs compare on the same
validation layouts. Scored alongside, all floored the same way: the median training
spectrum, the nearest training layout, and the |S21| of complex models given by --compare.

Run with the PyTorch venv:
  ~/pytorch/.venv/bin/python scripts/train_s21db.py --data data/pilot.h5 --out runs/surrogate/s21db_s0 \
      --compare runs/surrogate/a2_s0 runs/surrogate/b2_s0

Writes into --out: model.pt (best validation epoch), history.csv, metrics.json, val_pred.npz.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from surrogate import data as D                   # noqa: E402
from surrogate import metrics as MT               # noqa: E402
from surrogate.model import CNNA                  # noqa: E402
from train_surrogate import ARCHS, predict        # noqa: E402

SCALE = 10.0                                      # network units: (dB + 20) / 10


def s21_db(y, floor):
    """|S21| in dB, floored, from (n, 4, F) Re/Im arrays."""
    return np.maximum(20 * np.log10(np.hypot(y[:, 2], y[:, 3]) + 1e-12), floor)


def score(pred, true, cls):
    """Errors in dB of floored spectra (n, F)."""
    e = np.abs(pred - true)
    out = {"mae": e.mean(), "rmse": np.sqrt((e ** 2).mean()), "median_layout_mae": np.median(e.mean(1)),
           "mae_above_-20dB": e[true > -20].mean(), "bias_above_-20dB": (pred - true)[true > -20].mean(),
           "share_within_3dB": (e < 3).mean(), "r2": 1 - ((pred - true) ** 2).sum() / ((true - true.mean()) ** 2).sum()}
    out.update({f"mae_{c}": e[cls == c].mean() for c in np.unique(cls)})
    return {k: float(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="run folders of train_surrogate.py models")
    ap.add_argument("--floor", type=float, default=MT.DB_FLOOR)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="model initialisation and batch order")
    ap.add_argument("--n-train", type=int, default=None, help="use only this many training layouts (drawn by --seed)")
    ap.add_argument("--conn", action="store_true",
                    help="also give the network the connectivity class and narrowest port gap")
    ap.add_argument("--feed-map", action="store_true",
                    help="also give the network maps of the metal joined to port 1 and to port 2")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    dev = torch.device(args.device)

    full = D.load(args.data)
    tr_idx, va_idx = D.split_by_layout(len(full), args.val_frac, args.split_seed)
    if args.n_train is not None:
        tr_idx = np.sort(np.random.default_rng(args.seed).permutation(tr_idx)[:args.n_train])
    train, val = full.subset(tr_idx), full.subset(va_idx)
    t_tr, t_va = s21_db(train.y, args.floor), s21_db(val.y, args.floor)
    cls = val.meta["class"]
    extra = {"conn": args.conn, "feed_map": args.feed_map}
    tb, vb = D.Batcher(train, dev, 0.5, 0.5, **extra), D.Batcher(val, dev, **extra)
    tb.y = torch.as_tensor((t_tr + 20) / SCALE, dtype=torch.float32, device=dev)
    model = CNNA(n_freq=len(full.f), in_ch=3 + D.N_CONN * args.conn + 2 * args.feed_map, n_out=1).to(dev)
    print(f"{len(train)} train, {len(val)} val; {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * ((len(tb) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    to_db = lambda p: np.clip(p[:, 0] * SCALE - 20, args.floor, 0)

    hist, best, t0 = [], (np.inf, -1), time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        parts = []
        for x, y, _ in tb.batches(args.batch, True, gen):
            loss = torch.nn.functional.smooth_l1_loss(model(x)[:, 0], y, beta=0.1)     # quadratic below 1 dB
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            parts.append(loss.item())
        mae = float(np.abs(to_db(predict(model, vb)) - t_va).mean())
        hist.append({"epoch": ep, "loss": np.mean(parts), "val_mae_db": mae, "time_s": time.perf_counter() - t0})
        if mae < best[0]:
            best = (mae, ep)
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep, "f_hz": full.f}, out / "model.pt")
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"epoch {ep:4d} loss {np.mean(parts):.4f} val MAE {mae:.2f} dB best {best[0]:.2f}@{best[1]} "
                  f"{hist[-1]['time_s']:.0f}s", flush=True)
    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)

    model.load_state_dict(torch.load(out / "model.pt", map_location=dev, weights_only=False)["model"])
    pv, pt = to_db(predict(model, vb)), to_db(predict(model, D.Batcher(train, dev, **extra)))
    res = {"args": vars(args), "best_epoch": best[1],
           "train": score(pt, t_tr, train.meta["class"]), "val": score(pv, t_va, cls),
           "median_spectrum": score(np.broadcast_to(np.median(t_tr, axis=0), t_va.shape), t_va, cls),
           "nearest": score(s21_db(MT.nearest_neighbour(train.mask, train.y, val.mask), args.floor), t_va, cls)}
    for run in args.compare:
        ck = torch.load(Path(run) / "model.pt", map_location=dev, weights_only=False)
        a = ck["args"]
        assert (a["split_seed"], a["val_frac"], a.get("data")) == (args.split_seed, args.val_frac, args.data), run
        net, batcher = ARCHS[a.get("arch", "A")]
        m = net(n_freq=len(full.f), **({"f_hz": full.f} if a.get("arch") == "B" else {})).to(dev)
        m.load_state_dict(ck["model"])
        res[Path(run).name] = score(np.minimum(s21_db(predict(m, batcher(val, dev)), args.floor), 0), t_va, cls)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    np.savez(out / "val_pred.npz", name=val.name, f=full.f, true=t_va, pred=pv)
    for k, v in res.items():
        if isinstance(v, dict) and "mae" in v:
            print(f"{k:16s} " + " ".join(f"{a}={b:.2f}" for a, b in v.items()))


if __name__ == "__main__":
    main()
