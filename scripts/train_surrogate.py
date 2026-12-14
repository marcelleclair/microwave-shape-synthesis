"""Train a surrogate (option A by default; --arch) on a packed set and report the plan's metrics.

Run with the PyTorch venv:
  ~/pytorch/.venv/bin/python scripts/train_surrogate.py --data data/pilot.h5 --out runs/surrogate/a0

The split is by layout and fixed by --split-seed, so models with different --seed
(ensemble members) or --n-train (learning curve) share one validation set. The
nearest-neighbour baseline is scored on the same validation set. The held-out test
set is scored only with --test (never tune on it).

Writes into --out: model.pt (best validation epoch), history.csv, metrics.json and
val_examples.png.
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
from surrogate import data as D                   # noqa: E402
from surrogate import metrics as MT               # noqa: E402
from surrogate.model import CNNA, CNNA8, CNNB, SetTransformerD   # noqa: E402

ARCHS = {"A": (CNNA, D.Batcher), "A8": (CNNA8, D.Batcher), "B": (CNNB, D.Batcher), "D": (SetTransformerD, D.RectBatcher)}


@torch.no_grad()
def predict(model, batcher: D.Batcher, batch_size: int = 256) -> np.ndarray:
    model.eval()
    return np.concatenate([model(x).float().cpu().numpy() for x, _, _ in batcher.batches(batch_size, False)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=list(ARCHS), default="A",
                    help="A: CNN on the mask; A8: CNN to 8 x 8 with skips; B: CNN + frequency-conditioned decoder; "
                         "D: set transformer on the cuts")
    ap.add_argument("--test", default=None, help="packed held-out test set, scored once at the end")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="model initialisation and batch order")
    ap.add_argument("--n-train", type=int, default=None, help="use only this many training layouts")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--p-yflip", type=float, default=0.5)
    ap.add_argument("--p-xflip", type=float, default=0.25)
    ap.add_argument("--w-db", type=float, default=0.1)
    ap.add_argument("--w-pass", type=float, default=1.0)
    ap.add_argument("--w-mag", type=float, default=0.0, help="weight of the |S| (linear) squared-error term")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    full = D.load(args.data)
    tr_idx, va_idx = D.split_by_layout(len(full), args.val_frac, args.split_seed)
    if args.n_train is not None:
        tr_idx = np.sort(np.random.default_rng(args.seed).permutation(tr_idx)[:args.n_train])
    train, val = full.subset(tr_idx), full.subset(va_idx)
    print(f"{len(full)} layouts usable: {len(train)} train, {len(val)} val; {len(full.f)} frequencies")

    dev = torch.device(args.device)
    net, batcher = ARCHS[args.arch]
    tb = batcher(train, dev, args.p_yflip, args.p_xflip)
    vb = batcher(val, dev)
    kw = {"f_hz": full.f} if args.arch == "B" else {}
    model = net(n_freq=len(full.f), **kw).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"model: {n_par / 1e6:.2f} M parameters on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * ((len(tb) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)

    hist, best, t0 = [], (np.inf, -1), time.perf_counter()
    for ep in range(args.epochs):
        model.train()
        parts = []
        for x, y, w11 in tb.batches(args.batch, True, gen):
            loss, p = MT.loss_fn(model(x), y, w11, args.w_db, args.w_pass, args.w_mag)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            parts.append([loss.item(), p["mse"], p["db"], p["pass"]])
        tr = np.mean(parts, axis=0)
        ev = MT.evaluate(predict(model, vb), val.y)
        row = {"epoch": ep + 1, "loss": tr[0], "mse": tr[1], "db": tr[2], "pass": tr[3],
               "val_mean_err": ev["mean_err"], "val_p95_median": ev["p95_err_median"],
               "lr": sched.get_last_lr()[0], "time_s": time.perf_counter() - t0}
        hist.append(row)
        if ev["mean_err"] < best[0]:
            best = (ev["mean_err"], ep + 1)
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep + 1,
                        "f_hz": full.f, "n_freq": len(full.f)}, out / "model.pt")
        if ep == 0 or (ep + 1) % 10 == 0 or ep + 1 == args.epochs:
            print(f"epoch {ep + 1:4d} loss {tr[0]:.5f} val mean {ev['mean_err']:.4f} "
                  f"p95 {ev['p95_err_median']:.4f} best {best[0]:.4f}@{best[1]} {row['time_s']:.0f}s", flush=True)
    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)

    ck = torch.load(out / "model.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    pv = predict(model, vb)
    nn_pred = MT.nearest_neighbour(train.mask, train.y, val.mask)
    res = {"best_epoch": ck["epoch"], "n_params": n_par, "n_train": len(train), "n_val": len(val),
           "args": vars(args), "targets": MT.TARGETS, "mesh_noise_mean": MT.MESH_NOISE_MEAN,
           "val": MT.evaluate(pv, val.y), "val_breakdown": MT.breakdown(pv, val.y, val.meta),
           "val_nearest_neighbour": MT.evaluate(nn_pred, val.y)}
    if args.test:
        test = D.load(args.test)
        pt = predict(model, batcher(test, dev))
        res["test"] = MT.evaluate(pt, test.y)
        res["test_breakdown"] = MT.breakdown(pt, test.y, test.meta)
        res["test_nearest_neighbour"] = MT.evaluate(MT.nearest_neighbour(train.mask, train.y, test.mask), test.y)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    v, b = res["val"], res["val_nearest_neighbour"]
    print(f"best epoch {ck['epoch']}: val mean err {v['mean_err']:.4f} (NN baseline {b['mean_err']:.4f}), "
          f"p95 median {v['p95_err_median']:.4f} (NN {b['p95_err_median']:.4f}), "
          f"{v['mean_err_over_noise_floor']:.2f}x the mesh noise floor")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e = MT.complex_err(pv, val.y).reshape(len(val), -1).mean(1)
    pick = np.argsort(e)[np.linspace(0, len(e) - 1, 6).astype(int)]          # best to worst
    fig, axs = plt.subplots(2, 6, figsize=(20, 6.5))
    fg = full.f / 1e9
    db = lambda re, im: 20 * np.log10(np.maximum(np.hypot(re, im), 1e-4))
    for j, i in enumerate(pick):
        axs[0, j].imshow(val.mask[i], origin="lower", cmap="Greys", extent=[-15, 15, -15, 15])
        axs[0, j].set_title(f"{val.name[i]} {val.meta['class'][i]} err {e[i]:.3f}", fontsize=9)
        axs[0, j].set_xticks([]); axs[0, j].set_yticks([])
        for k, (lab, col) in enumerate((("S11", "C0"), ("S21", "C1"))):
            axs[1, j].plot(fg, db(val.y[i, 2 * k], val.y[i, 2 * k + 1]), col, label=f"{lab} openEMS")
            axs[1, j].plot(fg, db(pv[i, 2 * k], pv[i, 2 * k + 1]), col + "--", label=f"{lab} model")
            axs[1, j].plot(fg, db(nn_pred[i, 2 * k], nn_pred[i, 2 * k + 1]), col + ":", alpha=0.5,
                           label=f"{lab} nearest")
        axs[1, j].set_ylim(-50, 3); axs[1, j].grid(alpha=0.3); axs[1, j].set_xlabel("GHz")
    axs[1, 0].legend(fontsize=7); axs[1, 0].set_ylabel("dB")
    fig.tight_layout()
    fig.savefig(out / "val_examples.png", dpi=70)


if __name__ == "__main__":
    main()
