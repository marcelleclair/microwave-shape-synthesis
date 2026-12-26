"""Train a network that corrects the port cavity model's modes, for complex S11 and S21.

The network (surrogate/modal.py) shifts each mode's frequency, loss and coupling to the two ports, and a
line length at each port; it starts at zero correction, i.e. at the bare physics model, and its output is
passive by construction. Loss: mean |S - S_true| over S11 and S21 plus --w-db times the smooth L1 of |S21|
in dB. Same splits, inputs and left-out layouts as train_s21db.py --correct poles, so |S21| in dB compares
on the same validation layouts.

Run with the PyTorch venv:
  ~/pytorch/.venv/bin/python scripts/train_modal.py --data data/pilot.h5 --extra-data data/pilot2.h5 \
      --second-data data/strong_coupled.h5 --out runs/surrogate/modal_s0 --seed 0

Writes into --out: model.pt (best validation epoch), history.csv, metrics.json, val_pred.npz, val2_pred.npz.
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
from surrogate import poles as PR                 # noqa: E402
from surrogate.modal import ModalCorrection       # noqa: E402
from surrogate.model import CNNA                  # noqa: E402
from surrogate.physics import GROUPS              # noqa: E402

PHYS = ("geo", "width", "gap")


def loss_fn(pred, y, w11, w_db):
    e = torch.sqrt((pred[:, 0::2] - y[:, 0::2]) ** 2 + (pred[:, 1::2] - y[:, 1::2]) ** 2 + 1e-6).mean(-1)   # (n, 2)
    cplx = ((e[:, 0] * w11).sum() + e[:, 1].sum()) / (w11.sum() + len(e))
    db = lambda s: PR.curve_units(torch.complex(s[:, 2], s[:, 3]))
    return cplx + w_db * torch.nn.functional.smooth_l1_loss(db(pred), db(y), beta=0.1)


def score(pred, split):
    db = lambda y: np.maximum(20 * np.log10(np.hypot(y[:, 2], y[:, 3]) + 1e-12), MT.DB_FLOOR)
    e = MT.complex_err(pred, split.y).mean(-1)
    d = np.abs(db(pred) - db(split.y)).mean(-1)
    out = {**MT.evaluate(pred, split.y), "s21_db_mae": float(d.mean())}
    for c in np.unique(split.meta["class"]):
        i = split.meta["class"] == c
        out[c] = {"n": int(i.sum()), "s11": float(e[i, 0].mean()), "s21": float(e[i, 1].mean()), "s21_db_mae": float(d[i].mean())}
    return out


def predict(model, batcher):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(x).cpu().numpy() for x, _, _ in batcher.batches(256, False)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-data", default=None, help="another packed set whose layouts all join the training set")
    ap.add_argument("--second-data", default=None, help="another set: 20%% is scored as val2, the rest joins training")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--w-db", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gen, dev = torch.Generator().manual_seed(args.seed), torch.device(args.device)
    clean = lambda s: s.subset(np.flatnonzero(~s.meta["corner_joined"]))

    full = D.load(args.data)
    tr, va = D.split_by_layout(len(full), 0.1, args.split_seed)
    train, vals = full.subset(tr), {"val": clean(full.subset(va))}
    if args.extra_data:
        train = train.concat(D.load(args.extra_data))
    if args.second_data:
        second = D.load(args.second_data)
        tr2, va2 = D.split_by_layout(len(second), 0.2, args.split_seed)
        train, vals["val2"] = train.concat(second.subset(tr2)), clean(second.subset(va2))
    train = clean(train)
    kw = dict(conn=True, gap_lw=True, feed_map=True, phys=PHYS, port_cavity="fringe", port_modes=True)
    tb = D.Batcher(train, dev, 0.5, 0.5, **kw)
    vb = {k: D.Batcher(v, dev, **kw) for k, v in vals.items()}
    cnn = CNNA(in_ch=3 + D.N_CONN + 1 + 2 + sum(GROUPS[g] for g in PHYS))
    model = ModalCorrection(cnn.encoder, cnn.head[1].in_features, len(full.f) + 1, full.f).to(dev)
    print(f"{len(train)} train, " + ", ".join(f"{len(v)} {k}" for k, v in vals.items())
          + f"; {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters on {dev}")
    res = {"args": vars(args), "bare": {k: score(predict(model, vb[k]), v) for k, v in vals.items()}}
    line = lambda r: f"S {r['mean_err']:.4f} (S11 {r['mean_err_s11']:.4f} S21 {r['mean_err_s21']:.4f}) {r['s21_db_mae']:.3f} dB"
    print("zero correction: " + "; ".join(f"{k} {line(r)}" for k, r in res["bare"].items()), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * ((len(tb) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    yv, ones = torch.as_tensor(vals["val"].y), torch.ones(len(vals["val"]))
    hist, best, t0 = [], (np.inf, -1), time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        parts = []
        for x, y, w11 in tb.batches(args.batch, True, gen):
            loss = loss_fn(model(x), y, w11, args.w_db)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            parts.append((loss.item(), float(norm > args.clip)))
        p = predict(model, vb["val"])
        crit = loss_fn(torch.as_tensor(p), yv, ones, args.w_db).item()
        r = score(p, vals["val"])
        tl, cl = np.mean(parts, axis=0)
        hist.append({"epoch": ep, "loss": tl, "clipped": cl, "val_loss": crit, "val_mean_err": r["mean_err"],
                     "val_s21_db": r["s21_db_mae"], "time_s": time.perf_counter() - t0})
        if crit < best[0]:
            best = (crit, ep)
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep, "f_hz": full.f}, out / "model.pt")
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"epoch {ep:4d} loss {tl:.4f} clipped {cl:.2f} val {crit:.4f} {line(r)} best {best[0]:.4f}@{best[1]} "
                  f"{hist[-1]['time_s']:.0f}s", flush=True)
    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)

    model.load_state_dict(torch.load(out / "model.pt", map_location=dev, weights_only=False)["model"])
    res["best_epoch"] = best[1]
    res["train"] = score(predict(model, D.Batcher(train, dev, **kw)), train)
    for k, v in vals.items():
        p = predict(model, vb[k])
        res[k] = score(p, v)
        with torch.no_grad():
            c = [[z.cpu().numpy() for z in model.corrections(x)] for x, _, _ in vb[k].batches(256, False)]
        modes, dm, dp = (np.concatenate(z) for z in zip(*c))
        np.savez(out / f"{k}_pred.npz", name=v.name, f=full.f, true=v.y, pred=p, modes=modes, dm=dm, dp=dp)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    for k in ("train", *vals):
        print(f"{k:6s} {line(res[k])} p95 median {res[k]['p95_err_median']:.3f}")


if __name__ == "__main__":
    main()
