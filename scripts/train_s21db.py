"""Train a surrogate for |S21| only: option A's CNN or, with --arch D, the set transformer on the cuts.

A simpler goal than train_surrogate.py: no phase, no S11. Targets are floored at --floor
(-40 dB), and the loss is a smooth L1 on dB or, with --target lin, on linear |S21|; every run is
scored in both units, and the best epoch is picked in the units it trains on. Both flips keep S21, so both give full samples.
The layout split is the same as train_surrogate.py's, so runs compare on the same
validation layouts. Scored alongside, all floored the same way: the median training
spectrum, the nearest training layout, and the |S21| of complex models given by --compare.

Run with the PyTorch venv:
  ~/pytorch/.venv/bin/python scripts/train_s21db.py --data data/pilot.h5 --out runs/surrogate/s21db_s0 \
      --compare runs/surrogate/a2_s0 runs/surrogate/b2_s0

Writes into --out: model.pt (best validation epoch), history.csv, metrics.json, val_pred.npz
(and val2_pred.npz with --second-data).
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
from surrogate.model import CNNA, SetTransformerD # noqa: E402
from train_surrogate import ARCHS, predict        # noqa: E402

SCALE = 10.0                                      # network units: (dB + 20) / 10
LIN_SCALE = 0.25                                  # with --target lin: (|S21| - 0.25) / 0.25
lin = lambda db: 10 ** (db / 20)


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
    el = np.abs(lin(pred) - lin(true))
    out.update({"lin_mae": el.mean(), **{f"lin_mae_{c}": el[cls == c].mean() for c in np.unique(cls)}})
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
    ap.add_argument("--train-classes", nargs="+", choices=("connected", "coupled", "isolated"), default=None,
                    help="train only on layouts of these connectivity classes (validation keeps every class)")
    ap.add_argument("--select-classes", nargs="+", choices=("connected", "coupled", "isolated"), default=None,
                    help="pick the best epoch on validation layouts of these classes only (default: --train-classes)")
    ap.add_argument("--arch", choices=("A", "D"), default="A", help="A: CNN on the mask; D: set transformer on the cuts")
    ap.add_argument("--target", choices=("db", "lin"), default="db", help="train on |S21| in dB or linear")
    ap.add_argument("--poles", type=int, default=0,
                    help="predict this many pole pairs and residues of S21 instead of the curve (0: the curve)")
    ap.add_argument("--pole-loss", choices=("pole", "curve", "both"), default="both",
                    help="with --poles: match the fitted poles and residues, the dB curve they give, or both")
    ap.add_argument("--pole-match", choices=("slot", "best"), default="slot",
                    help="with --poles: compare predicted and fitted poles slot by slot (sorted by frequency) "
                         "or in the cheapest ordering per layout (ignored with --pole-order min)")
    ap.add_argument("--pole-order", choices=("fixed", "min"), default="fixed",
                    help="with --poles: fit every layout with exactly --poles pairs, or with the fewest pairs "
                         "(up to --poles) that reach --pole-tol; min gives every slot an existence logit and "
                         "matches fitted poles to slots by the Hungarian algorithm")
    ap.add_argument("--pole-tol", type=float, default=0.02,
                    help="with --pole-order min: mean complex fit error to reach (about the mesh noise floor, 0.019; "
                         "a lower tol raises the order to follow mesh noise)")
    ap.add_argument("--fscale", type=float, default=1.0,
                    help="with --poles: map the band to 1 + fscale (f / 3 GHz - 1); 0.3 gives Feng's 0.9 to 1.1")
    ap.add_argument("--select", choices=("curve", "pole"), default="curve",
                    help="pick the best epoch on validation dB error of the curve, or (with --poles) on the "
                         "validation pole term")
    ap.add_argument("--conn", action="store_true",
                    help="also give the network the connectivity class and narrowest port gap")
    ap.add_argument("--gap-lw", action="store_true",
                    help="with --conn, option A only: also give the length / width of the gap between the feeds")
    ap.add_argument("--keep-corner", action="store_true",
                    help="train on layouts whose feeds are joined only through a metal corner too (labelled "
                         "unconnected, but openEMS conducts there; always left out of validation)")
    ap.add_argument("--feed-map", action="store_true",
                    help="also give the network maps of the metal joined to port 1 and to port 2")
    ap.add_argument("--cavity", action="store_true", help="option A only: give the head the cavity-model |S21| "
                    "curve of the metal shape (surrogate/physics.py; cached in data/cache)")
    ap.add_argument("--cavity-eps", type=float, default=3.5, help="cavity model effective permittivity")
    ap.add_argument("--cavity-q", type=float, default=30.0, help="cavity model Q of every mode (Q 10 matches "
                    "openEMS better alone but trains worse)")
    ap.add_argument("--cavity-q2", type=float, default=None, help="also give a second cavity curve at this Q "
                    "(same permittivity)")
    ap.add_argument("--port-cavity", nargs="?", const="fringe", choices=("plain", "fringe"),
                    default=None, help="option A only: give the head the |S21| curve of "
                    "the cavity model with capacitive gaps and 50-ohm ports too (not zero for coupled layouts); "
                    "fringe (default) models the edge fields, plain does not")
    ap.add_argument("--correct", choices=("db", "poles"), default=None, help="with --port-cavity: predict a "
                    "correction to its curve, starting at zero, added in dB or to the poles and residues fitted to "
                    "it (--poles K, --pole-loss curve)")
    ap.add_argument("--residue-gain", type=float, default=1.0, help="with --correct poles: multiply the residue "
                    "corrections, i.e. their step size, by this")
    ap.add_argument("--clip", type=float, default=1.0, help="with --poles: largest gradient norm")
    ap.add_argument("--train-frac", type=float, default=1.0, help="train on this share of all training layouts "
                    "(--extra-data and --second-train included; drawn with --seed), for learning curves; raise "
                    "--epochs to keep the number of steps")
    ap.add_argument("--extra-data", default=None, help="another packed set whose layouts all join the training "
                    "set; validation stays the --data split")
    ap.add_argument("--second-data", default=None, help="another packed set with a validation part of its own: "
                    "--second-val-frac of it (by --split-seed) is scored as val2 and never trained on; the best "
                    "epoch is still picked on the --data split")
    ap.add_argument("--second-val-frac", type=float, default=0.2)
    ap.add_argument("--second-train", action="store_true", help="train on the rest of --second-data too")
    ap.add_argument("--phys", default="", help="option A only: physics-informed input maps, comma-separated "
                    "groups of surrogate/physics.py: geo (path length through the metal from each feed, and "
                    "port to port), width (metal run lengths in x and y), gap (empty run lengths in x and y)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--width", type=float, default=1.0, help="option A only: multiply every CNN stage width (32 to 256) by this")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.phys = tuple(g for g in args.phys.split(",") if g)
    assert not ((args.cavity or args.port_cavity) and args.arch == "D"), "--cavity and --port-cavity are for option A"
    from surrogate.physics import GROUPS
    assert set(args.phys) <= set(GROUPS), f"--phys groups: {', '.join(GROUPS)}"
    assert not (args.phys and args.arch == "D"), "--phys is for option A"
    if args.gap_lw and (args.arch == "D" or not args.conn):
        ap.error("--gap-lw needs --conn and the CNN (--arch A)")
    if args.arch == "D" and args.feed_map:
        ap.error("--feed-map needs the CNN (--arch A)")
    if args.select == "pole" and (not args.poles or args.pole_loss == "curve"):
        ap.error("--select pole needs --poles with a pole term (--pole-loss pole or both)")
    if args.correct:
        ok = args.port_cavity and args.target == "db" and (
            not args.poles if args.correct == "db" else
            args.poles and args.pole_loss == "curve" and args.pole_order == "fixed" and args.fscale == 1)
        if not ok:
            ap.error("--correct needs --port-cavity; db the plain curve output in dB, poles --poles K --pole-loss curve "
                     "with fixed order and fscale 1")
    if args.poles and args.target != "db":
        ap.error("--poles trains on dB curves only")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    dev = torch.device(args.device)

    full = D.load(args.data)
    tr_idx, va_idx = D.split_by_layout(len(full), args.val_frac, args.split_seed)
    args.select_classes = args.select_classes or args.train_classes
    if args.train_classes:
        tr_idx = tr_idx[np.isin(full.meta["class"][tr_idx], args.train_classes)]
    if args.n_train is not None:
        tr_idx = np.sort(np.random.default_rng(args.seed).permutation(tr_idx)[:args.n_train])
    train, val = full.subset(tr_idx), full.subset(va_idx)
    if args.extra_data:
        train = train.concat(D.load(args.extra_data))
    val2 = None
    if args.second_data:
        second = D.load(args.second_data)
        tr2, va2 = D.split_by_layout(len(second), args.second_val_frac, args.split_seed)
        val2 = second.subset(va2)
        val2 = val2.subset(np.flatnonzero(~val2.meta["corner_joined"]))
        if args.second_train:
            train = train.concat(second.subset(tr2))
    # after the split, so it stays the same as in runs that kept these layouts
    n_tr, n_va = len(train), len(val)
    val = val.subset(np.flatnonzero(~val.meta["corner_joined"]))
    if not args.keep_corner:
        train = train.subset(np.flatnonzero(~train.meta["corner_joined"]))
    n_kept = len(train)
    if args.train_frac < 1:
        pick = np.random.default_rng(args.seed).permutation(n_kept)[:round(args.train_frac * n_kept)]
        train = train.subset(np.sort(pick))
    print(f"corner-joined layouts left out: {n_tr - n_kept} train, {n_va - len(val)} val")
    t_tr, t_va = s21_db(train.y, args.floor), s21_db(val.y, args.floor)
    cls = val.meta["class"]
    exist = args.pole_order == "min"
    match = "hungarian" if exist else args.pole_match
    n_f = (5 if exist else 4) * args.poles + 1 if args.poles else len(full.f)
    cav = [(args.cavity_eps, q) for q in (args.cavity_q, args.cavity_q2) if q is not None] if args.cavity else None
    if args.arch == "D":
        batcher, extra = D.RectBatcher, {"conn": args.conn}
        model = SetTransformerD(n_freq=n_f, n_feat=D.N_TOKEN_FEATURES + D.N_CONN * args.conn, n_out=1).to(dev)
    else:
        batcher, extra = D.Batcher, {"conn": args.conn, "feed_map": args.feed_map, "phys": args.phys,
                                     "cavity": cav, "gap_lw": args.gap_lw, "port_cavity": args.port_cavity,
                                     "port_poles": args.poles if args.correct == "poles" else 0}
        model = CNNA(n_freq=n_f, in_ch=3 + D.N_CONN * args.conn + args.gap_lw + 2 * args.feed_map
                     + sum(GROUPS[g] for g in args.phys), n_out=1, n_extra=(len(full.f) + 1) * (len(cav or ()) + bool(args.port_cavity))
                     + (n_f if args.correct == "poles" else 0),
                     widths=tuple(round(w * args.width) for w in (32, 64, 128, 256, 256))).to(dev)
    tb, vb = batcher(train, dev, 0.5, 0.5, **extra), batcher(val, dev, **extra)
    if args.target == "lin":
        units, to_db = (lin(t_tr) - 0.25) / LIN_SCALE, lambda p: np.clip(
            20 * np.log10(np.maximum(p[:, 0] * LIN_SCALE + 0.25, 1e-12)), args.floor, 0)
        val_mae = lambda p: float(np.abs(lin(p) - lin(t_va)).mean())
    else:
        units, to_db = (t_tr + 20) / SCALE, lambda p: np.clip(p[:, 0] * SCALE - 20, args.floor, 0)
        val_mae = lambda p: float(np.abs(p - t_va).mean())
    if args.select_classes:                       # pick the best epoch on validation layouts of these classes
        sel, unit = np.isin(cls, args.select_classes), (lin if args.target == "lin" else lambda x: x)
        val_mae = lambda p: float(np.abs(unit(p[sel]) - unit(t_va[sel])).mean())
    if args.correct == "db":
        model = PR.CurveCorrection(model)
    if args.poles:
        to_db = lambda p: np.clip(PR.hard_db(p[:, 0]), args.floor, 0)
    if args.correct == "poles":                   # no fitted targets: the loss is on the curve only
        curve = PR.curve_units(torch.as_tensor(train.y[:, 2] + 1j * train.y[:, 3])).numpy()
        units = np.concatenate([curve, np.zeros((len(curve), 2 * n_f), np.float32)], axis=1)
        model = PR.PoleCorrection(model, full.f, args.residue_gain).to(dev)
    elif args.poles:
        S = train.y[:, 2] + 1j * train.y[:, 3]
        fit = dict(K=args.poles, scale=args.fscale, order=args.pole_order, tol=args.pole_tol)
        raw, wt = PR.targets(full.f, S, **fit)
        curve = PR.curve_units(torch.as_tensor(S)).numpy()
        units = np.concatenate([curve, raw, wt], axis=1)
        start = np.median(raw[train.meta["class"] == "connected"], axis=0)
        if exist:                                 # existence logits start at the share of layouts using each slot
            K = args.poles
            share = raw[:, 4 * K:5 * K].mean(axis=0).clip(0.05, 0.95)
            start[4 * K:5 * K] = np.log(share / (1 - share))
            print("fitted pole pairs per training layout:", np.bincount(raw[:, 4 * K:5 * K].sum(1).astype(int),
                                                                         minlength=K + 1).tolist())
        model = PR.PoleNet(model, full.f, start, args.fscale, exist).to(dev)
        if args.select == "pole":
            r, w = PR.targets(full.f, val.y[:, 2] + 1j * val.y[:, 3], **fit)
            raw_va, wt_va = (torch.as_tensor(z, device=dev) for z in (r, w))
            sel_t = torch.as_tensor(np.isin(cls, args.select_classes) if args.select_classes else np.ones(len(cls), bool),
                                    device=dev)
    tb.y = torch.as_tensor(units, dtype=torch.float32, device=dev)
    smooth_l1 = torch.nn.functional.smooth_l1_loss

    def pole_loss(x, y):
        curve, raw, wt = y.split((len(full.f), n_f, n_f), dim=1)
        out, loss = model.raw(x), 0.0
        if args.pole_loss != "pole":
            loss = loss + smooth_l1(PR.curve_units(model.decode(out)), curve, beta=0.1)
        if args.pole_loss != "curve":
            num, den = PR.pole_term(out, raw, wt, match)
            loss = loss + num / den
        return loss
    print(f"{len(train)} train, {len(val)} val; {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * ((len(tb) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)

    if args.correct:
        print(f"zero correction: val MAE {val_mae(to_db(predict(model, vb))):.3f} db")
    hist, best, t0 = [], (np.inf, -1), time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        parts = []
        for x, y, _ in tb.batches(args.batch, True, gen):
            loss = pole_loss(x, y) if args.poles else smooth_l1(model(x)[:, 0], y, beta=0.1)     # quadratic below 1 dB or 0.025
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.poles:                        # narrow resonances give gradient spikes
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            parts.append(loss.item())
        mae = val_mae(to_db(predict(model, vb)))
        hist.append({"epoch": ep, "loss": np.mean(parts), f"val_mae_{args.target}": mae})
        if args.select == "pole":                 # validation pole term, on the layouts --select-classes names
            with torch.no_grad():
                o = torch.cat([model.raw(x) for x, _, _ in vb.batches(256, False)])
                num, den = PR.pole_term(o[sel_t], raw_va[sel_t], wt_va[sel_t], match)
            hist[-1]["val_pole"] = float(num / den)
        hist[-1]["time_s"] = time.perf_counter() - t0
        crit = hist[-1]["val_pole"] if args.select == "pole" else mae
        if crit < best[0]:
            best = (crit, ep)
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep, "f_hz": full.f}, out / "model.pt")
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"epoch {ep:4d} loss {np.mean(parts):.4f} val MAE {mae:.3f} {args.target} "
                  + (f"val pole {hist[-1]['val_pole']:.4f} " if args.select == "pole" else "")
                  + f"best {best[0]:.3f}@{best[1]} "
                  f"{hist[-1]['time_s']:.0f}s", flush=True)
    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)

    model.load_state_dict(torch.load(out / "model.pt", map_location=dev, weights_only=False)["model"])
    pv, pt = to_db(predict(model, vb)), to_db(predict(model, batcher(train, dev, **extra)))
    res = {"args": vars(args), "best_epoch": best[1],
           "train": score(pt, t_tr, train.meta["class"]), "val": score(pv, t_va, cls),
           "median_spectrum": score(np.broadcast_to(np.median(t_tr, axis=0), t_va.shape), t_va, cls),
           "nearest": score(s21_db(MT.nearest_neighbour(train.mask, train.y, val.mask), args.floor), t_va, cls)}
    if val2 is not None:
        t2, p2 = s21_db(val2.y, args.floor), to_db(predict(model, batcher(val2, dev, **extra)))
        res["val2"] = score(p2, t2, val2.meta["class"])
        np.savez(out / "val2_pred.npz", name=val2.name, f=full.f, true=t2, pred=p2)
    for run in args.compare:
        ck = torch.load(Path(run) / "model.pt", map_location=dev, weights_only=False)
        a = ck["args"]
        assert (a["split_seed"], a["val_frac"], a.get("data")) == (args.split_seed, args.val_frac, args.data), run
        net, other_batcher = ARCHS[a.get("arch", "A")]
        m = net(n_freq=len(full.f), **({"f_hz": full.f} if a.get("arch") == "B" else {})).to(dev)
        m.load_state_dict(ck["model"])
        res[Path(run).name] = score(np.minimum(s21_db(predict(m, other_batcher(val, dev)), args.floor), 0), t_va, cls)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    more = {}
    if args.poles:
        with torch.no_grad():
            more["raw"] = np.concatenate([model.raw(x).cpu().numpy() for x, _, _ in vb.batches(256, False)])
        more.update(n_poles=args.poles, fscale=args.fscale, exist=exist, pole_tol=args.pole_tol)
    np.savez(out / "val_pred.npz", name=val.name, f=full.f, true=t_va, pred=pv, **more)
    for k, v in res.items():
        if isinstance(v, dict) and "mae" in v:
            print(f"{k:16s} " + " ".join(f"{a}={b:.3f}" for a, b in v.items()))


if __name__ == "__main__":
    main()
