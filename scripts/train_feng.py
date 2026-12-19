"""Feng et al.'s pole-residue neuro-TF on a fixed-cut-count set (step 2 of the Feng experiments).

Cut parameters (clipped edges of each cut) go into two small MLPs that give S21's poles and its
residues and constant (surrogate/feng.py). Targets: each training layout fitted with the fewest pole
pairs that reach --tol, then raised to a common order by Feng's pole splitting (--mode track), or
fitted at the highest order directly (--mode brute, Feng's "brute force" comparison). Training runs
in Feng's two stages: on the poles and residues (--epochs-pre), then on S21 itself (--epochs-refine).

Uses train_s21db.py's layout split (--split-seed, --val-frac), so the validation layouts are the
same as the CNN's and the scores compare directly with its connected-layout numbers (two_cut, CNN
with --conn --feed-map, all classes trained: 3.16 +- 0.12 dB). Only --classes layouts are trained
and scored (default connected). Every layout of those classes must have the same number of cuts.

Scored alongside on the same validation layouts: the median training spectrum, the training layout
nearest in parameter space, and for the poles, the median training poles.

Run with the PyTorch venv on the GPU (the default when there is one; on the CPU a run takes about 1.5 h):
  ~/pytorch/.venv/bin/python scripts/train_feng.py --data data/two_cut.h5 --out runs/feng/track_s0

Writes into --out: model.pt (best validation epoch), history.csv, metrics.json, tracking.json and
val_pred.npz (plot it with plot_s21db_pred.py).
"""
from __future__ import annotations

import argparse
import copy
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
from surrogate import feng as FG                  # noqa: E402
from surrogate import poles as PR                 # noqa: E402
from train_s21db import score                     # noqa: E402

FLOOR = -40.0


def db(S):
    return np.maximum(20 * np.log10(np.abs(S) + 1e-12), FLOOR)


def strong_poles(f, p, r, scale, min_weight=0.5):
    """Frequencies (Hz) of poles in the band whose peak contribution to |S21| is at least 0.05."""
    w = PR.pole_weight(f, p, r, scale) / 0.1
    fp = p.imag * PR.F0
    return fp[(w >= min_weight) & (fp >= f[0]) & (fp <= f[-1])], fp, w


def pole_error_mhz(f, fitted, raws, K, scale):
    """Pole frequency errors (MHz) over the strong in-band fitted poles. fitted: per layout (poles,
    residues); raws: (n, 4 K + 1).

    nearest: distance to the nearest strong predicted pole (any predicted pole if none is strong).
    Lenient: extra predicted poles cost nothing, so many poles across the band score well.
    matched: one-to-one (Hungarian) assignment of fitted to predicted poles, every predicted pole used
    at most once, as in the plan doc's best-assignment scores. Fitted poles left over when a layout
    has more strong fitted poles than predicted ones are counted in unmatched, not in the mean.
    extra: strong in-band predicted poles beyond the number of strong fitted ones, per layout."""
    near, matched, unmatched, extra = [], [], 0, []
    for (p_t, r_t), raw in zip(fitted, raws):
        ft, _, _ = strong_poles(f, p_t, r_t, scale)
        p_p, r_p, _, _ = PR.unpack(raw, K)
        fs, fp, w = strong_poles(f, p_p, r_p, scale)
        cand = fp[w >= 0.5] if (w >= 0.5).any() else fp
        near += [np.abs(cand - x).min() / 1e6 for x in ft]
        extra.append(max(len(fs) - len(ft), 0))
        if len(ft):
            cost = np.abs(ft[:, None] - fp[None]) / 1e6
            if len(ft) <= len(fp):
                matched += cost[np.arange(len(ft)), PR.assign(cost)].tolist()
            else:
                matched += cost.T[np.arange(len(fp)), PR.assign(cost.T)].tolist()
                unmatched += len(ft) - len(fp)
    mean = lambda v: float(np.mean(v)) if v else float("nan")
    return {"nearest": mean(near), "matched": mean(matched), "unmatched": unmatched,
            "extra_per_layout": mean(extra), "n_fitted": len(near)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", nargs="+", choices=D.CLASSES, default=["connected"])
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=None, help="use only this many training layouts (drawn by --seed)")
    ap.add_argument("--mode", choices=("track", "brute"), default="track",
                    help="track: minimum order per layout, then pole splitting; brute: every layout at the highest order")
    ap.add_argument("--kmax", type=int, default=10, help="most pole pairs a fit may use")
    ap.add_argument("--tol", type=float, default=0.02,
                    help="mean complex fit error for the minimum order (about the mesh noise floor, 0.019; "
                         "a lower tol raises the order to follow mesh noise)")
    ap.add_argument("--fscale", type=float, default=0.3, help="1 + fscale (f / 3 GHz - 1); 0.3: Feng's 0.9 to 1.1")
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    ap.add_argument("--epochs-pre", type=int, default=3000, help="stage 1: on poles and residues (full batch)")
    ap.add_argument("--epochs-refine", type=int, default=3000, help="stage 2: on S21")
    ap.add_argument("--refine-loss", choices=("complex", "db", "both"), default="both",
                    help="stage 2 loss: mean complex error (Feng), smooth L1 on the dB curve, or both")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-refine", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="the GPU is 150 to 200 times faster here (complex decode, full batch)")
    args = ap.parse_args()
    if args.epochs_pre <= 0 and args.epochs_refine <= 0:
        ap.error("--epochs-pre and --epochs-refine cannot both be 0")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    full = D.load(args.data)
    tr_idx, va_idx = D.split_by_layout(len(full), args.val_frac, args.split_seed)
    tr_idx = tr_idx[np.isin(full.meta["class"][tr_idx], args.classes)]
    va_idx = va_idx[np.isin(full.meta["class"][va_idx], args.classes)]
    if args.n_train is not None:
        tr_idx = np.sort(np.random.default_rng(args.seed).permutation(tr_idx)[:args.n_train])
    train, val = full.subset(tr_idx), full.subset(va_idx)
    n_cuts = np.unique(np.concatenate([train.meta["n_rects"], val.meta["n_rects"]]))
    if len(n_cuts) != 1:
        ap.error(f"layouts have {n_cuts.tolist()} cuts; Feng's MLP needs one fixed parameter vector")
    R, f = int(n_cuts[0]), full.f
    rect_tr, rect_va = train.rects[:, :R], val.rects[:, :R]
    S_tr, S_va = train.y[:, 2] + 1j * train.y[:, 3], val.y[:, 2] + 1j * val.y[:, 3]
    log(f"{len(train)} train, {len(val)} val ({' '.join(args.classes)}), {R} cuts, {4 * R} parameters")

    # ---- targets: minimum-order fits, then tracking or brute force ----
    t0 = time.perf_counter()
    fits = [PR.fit_min_order(f, y, args.kmax, args.tol, args.fscale) for y in S_tr]
    orders = np.array([k for *_, k in fits])
    errs = np.array([e for *_, e, _ in fits])
    log(f"minimum order (pole pairs) per training layout: {dict(zip(*(u.tolist() for u in np.unique(orders, return_counts=True))))}; "
        f"fit error mean {errs.mean():.4f}, {np.mean(errs > args.tol):.1%} above tol ({time.perf_counter() - t0:.0f} s)")
    N = int(orders.max())
    Dtr = FG.distances(rect_tr)
    if args.mode == "track":
        tracked, splits = FG.track([(p, r) for p, r, *_ in fits], Dtr, log)
        dvals = [d for _, _, d, *_ in fits]
        # tracking must not change the responses
        drift = max(np.abs(PR.response(f, p, r, d, args.fscale) - PR.response(f, *fits[i][:3], args.fscale)).max()
                    for i, ((p, r), d) in enumerate(zip(tracked, dvals)))
        log(f"tracked to {N} pole pairs; {splits.sum()} splits; largest change of a response {drift:.1e}")
    else:
        refit = [PR.vector_fit(f, y, N, scale=args.fscale) for y in S_tr]
        tracked, dvals, splits = [(p, r) for p, r, _ in refit], [d for *_, d in refit], np.zeros(len(S_tr), int)
        e = np.mean([np.mean(np.abs(PR.response(f, p, r, d, args.fscale) - y)) for (p, r, d), y in zip(refit, S_tr)])
        log(f"brute force: every layout refitted at {N} pole pairs, fit error mean {e:.4f}")
    raw = np.array([np.concatenate([PR.encode(p, r), [d]]) for (p, r), d in zip(tracked, dvals)], np.float32)
    nn_layout = Dtr.argmin(1)                     # how smooth are the targets? raw distance to the nearest layout
    log(f"raw target jump to the nearest training layout: median {np.median(np.abs(raw - raw[nn_layout]).mean(1)):.3f}")

    # ---- inputs, with the flips as extra samples (both keep S21) ----
    flips = [(False, False), (True, False), (False, True), (True, True)]
    X = np.concatenate([FG.features(FG.flip(rect_tr, fx, fy)) for fx, fy in flips]).astype(np.float32)
    Y_raw = np.tile(raw, (len(flips), 1))
    Y_S = np.tile(S_tr, (len(flips), 1))
    X_va = FG.features(rect_va).astype(np.float32)
    model = FG.FengNet(X.shape[1], N, f, X.mean(0), X.std(0) + 1e-6, np.median(raw, axis=0),
                       tuple(args.hidden), args.fscale).to(dev)
    log(f"FengNet: {sum(p.numel() for p in model.parameters())} parameters, hidden {args.hidden}")
    Xt, Yr, Ys = (torch.as_tensor(z, device=dev) for z in (X, Y_raw, Y_S.astype(np.complex64)))
    Xv = torch.as_tensor(X_va, device=dev)
    t_va = db(S_va)
    Yc = PR.curve_units(Ys)

    def val_db():
        model.eval()
        with torch.no_grad():
            pred = model(Xv).cpu().numpy()
        model.train()
        return db(pred), float(np.abs(db(pred) - t_va).mean())

    hist, best = [], (np.inf, None, 0)
    t0 = time.perf_counter()
    for stage, epochs, lr in (("pre", args.epochs_pre, args.lr), ("refine", args.epochs_refine, args.lr_refine)):
        if epochs == 0:
            continue
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for ep in range(1, epochs + 1):
            if stage == "pre":
                loss = torch.mean((model.raw(Xt) - Yr) ** 2)
            else:
                Sp, loss = model(Xt), 0.0
                if args.refine_loss != "db":
                    loss = loss + (Sp - Ys).abs().mean()
                if args.refine_loss != "complex":
                    loss = loss + torch.nn.functional.smooth_l1_loss(PR.curve_units(Sp), Yc, beta=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ep % args.eval_every == 0 or ep == epochs:
                _, mae = val_db()
                hist.append({"stage": stage, "epoch": ep, "loss": loss.item(), "val_mae_db": mae,
                             "time_s": time.perf_counter() - t0})
                if stage == "refine" or args.epochs_refine == 0:
                    if mae < best[0]:
                        best = (mae, copy.deepcopy(model.state_dict()), ep)
                if ep % (10 * args.eval_every) == 0 or ep == epochs:
                    log(f"{stage} epoch {ep:5d} loss {loss.item():.4f} val MAE {mae:.3f} dB "
                        f"best {best[0]:.3f}@{best[2]} {time.perf_counter() - t0:.0f}s")
        if stage == "pre":
            hist[-1]["end_of_stage"] = True
            pre_mae = hist[-1]["val_mae_db"]
    if best[1] is None:                           # no finite validation error (a diverged run): keep the last state
        log("warning: no epoch had a finite validation error; saving the last state")
        best = (float("nan"), copy.deepcopy(model.state_dict()), ep)
    model.load_state_dict(best[1])
    torch.save({"model": best[1], "args": vars(args), "epoch": best[2], "f_hz": f, "n_poles": N}, out / "model.pt")
    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["stage", "epoch", "loss", "val_mae_db", "time_s", "end_of_stage"])
        w.writeheader()
        w.writerows(hist)

    # ---- scores ----
    pv, _ = val_db()
    with torch.no_grad():
        model.eval()
        pt = db(model(torch.as_tensor(FG.features(rect_tr).astype(np.float32), device=dev)).cpu().numpy())
        raw_va = model.raw(Xv).cpu().numpy()
    t_tr, cls_va, cls_tr = db(S_tr), val.meta["class"], train.meta["class"]
    nearest = FG.distances(rect_va, rect_tr, scale=FG.features(rect_tr).std(0) + 1e-6).argmin(1)
    val_fits = [PR.fit_min_order(f, y, args.kmax, args.tol, args.fscale)[:2] for y in S_va]
    res = {"args": vars(args), "best_epoch": best[2], "n_poles": N,
           "train": score(pt, t_tr, cls_tr), "val": score(pv, t_va, cls_va),
           "val_after_stage_1_mae": pre_mae if args.epochs_pre else None,
           "median_spectrum": score(np.broadcast_to(np.median(t_tr, axis=0), t_va.shape), t_va, cls_va),
           "nearest_in_parameters": score(t_tr[nearest], t_va, cls_va),
           "pole_error_mhz": {"model": pole_error_mhz(f, val_fits, raw_va, N, args.fscale),
                              "median_training_poles": pole_error_mhz(f, val_fits, np.tile(np.median(raw, 0), (len(val), 1)),
                                                                      N, args.fscale)},
           "min_order_train": {int(k): int(v) for k, v in zip(*np.unique(orders, return_counts=True))}}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    (out / "tracking.json").write_text(json.dumps({"names": train.name.tolist(), "min_order": orders.tolist(),
                                                   "fit_error": errs.tolist(), "splits": splits.tolist(),
                                                   "log": log_lines}, indent=1))
    np.savez(out / "val_pred.npz", name=val.name, f=f, true=t_va, pred=pv, raw=raw_va, n_poles=N,
             fscale=args.fscale, exist=False, pole_tol=args.tol)
    for k in ("train", "val", "median_spectrum", "nearest_in_parameters"):
        print(f"{k:22s} mae={res[k]['mae']:.3f} dB, lin_mae={res[k]['lin_mae']:.4f}")
    for k, v in res["pole_error_mhz"].items():
        print(f"pole frequency error, {k:21s} matched {v['matched']:4.0f} MHz, nearest {v['nearest']:4.0f} MHz, "
              f"extra strong poles per layout {v['extra_per_layout']:.2f}, unmatched {v['unmatched']} of {v['n_fitted']}")


if __name__ == "__main__":
    main()
