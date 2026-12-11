"""Loss terms and the plan's metrics.

Arrays are (n, 4, F): Re S11, Im S11, Re S21, Im S21.
"""
from __future__ import annotations

import numpy as np
import torch

DB_FLOOR = -40.0
MESH_NOISE_MEAN = 0.021      # median per-layout mean complex error, 0.25 vs 0.125 mm (M1, 50 layouts)
TARGETS = {"mean_err": 0.04, "p95_err": 0.15, "s21_db_err": 0.5}


def _db(re, im):
    mag = torch.sqrt(re ** 2 + im ** 2 + 1e-12)
    return 20 * torch.log10(mag.clamp(min=10 ** (DB_FLOOR / 20)))


def loss_fn(pred, y, w11, w_db: float = 0.1, w_pass: float = 1.0, w_mag: float = 0.0):
    """MSE on Re/Im, a small dB term (floored at -40 dB), a magnitude term and a passivity penalty.

    The magnitude term is the squared error of |S11| and |S21| in linear units. MSE on Re/Im
    alone pulls |S| towards zero wherever the phase is uncertain (opposite phases cancel);
    unlike the dB term, its gradient stays bounded.

    w11 (n,) weights the S11 terms per sample (0 for left-right flipped copies).
    The passivity penalty applies to every sample: a left-right flipped copy's
    S11 output stands for S22, and |S22|^2 + |S21|^2 <= 1 holds too.
    """
    w = torch.stack([w11, w11, torch.ones_like(w11), torch.ones_like(w11)], dim=1)[..., None]  # (n,4,1)
    n_f = pred.shape[-1]
    mse = ((pred - y) ** 2 * w).sum() / (w.sum() * n_f)
    wp = w[:, ::2]                                                          # (n,2,1) per port
    dbp = torch.stack([_db(pred[:, 0], pred[:, 1]), _db(pred[:, 2], pred[:, 3])], dim=1)
    dbt = torch.stack([_db(y[:, 0], y[:, 1]), _db(y[:, 2], y[:, 3])], dim=1)
    db = (((dbp - dbt) / -DB_FLOOR) ** 2 * wp).sum() / (wp.sum() * n_f)
    magp = torch.stack([torch.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2 + 1e-8),
                        torch.sqrt(pred[:, 2] ** 2 + pred[:, 3] ** 2 + 1e-8)], dim=1)
    magt = torch.stack([torch.hypot(y[:, 0], y[:, 1]), torch.hypot(y[:, 2], y[:, 3])], dim=1)
    mag = ((magp - magt) ** 2 * wp).sum() / (wp.sum() * n_f)
    pw = (pred ** 2).sum(dim=1)                                             # |S11|^2 + |S21|^2
    pas = torch.relu(pw - 1).pow(2).mean()
    total = mse + w_db * db + w_mag * mag + w_pass * pas
    return total, {"mse": mse.item(), "db": db.item(), "mag": mag.item(), "pass": pas.item()}


def complex_err(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|S_pred - S_true| per layout, port and frequency: (n, 2, F)."""
    return np.sqrt((pred[:, 0::2] - y[:, 0::2]) ** 2 + (pred[:, 1::2] - y[:, 1::2]) ** 2)


def evaluate(pred: np.ndarray, y: np.ndarray) -> dict:
    e = complex_err(pred, y)
    per_layout_p95 = np.percentile(e.reshape(len(e), -1), 95, axis=1)
    mag21_t = np.hypot(y[:, 2], y[:, 3])
    mag21_p = np.hypot(pred[:, 2], pred[:, 3])
    db = lambda m: 20 * np.log10(np.maximum(m, 1e-6))
    pb = mag21_t > 10 ** (-20 / 20)
    pas = (pred ** 2).sum(axis=1)
    out = {
        "n": int(len(e)),
        "mean_err": float(e.mean()),
        "mean_err_s11": float(e[:, 0].mean()),
        "mean_err_s21": float(e[:, 1].mean()),
        "p95_err_median": float(np.median(per_layout_p95)),
        "p95_err_mean": float(per_layout_p95.mean()),
        "share_p95_below_target": float((per_layout_p95 < TARGETS["p95_err"]).mean()),
        "s21_db_err_passband": float(np.abs(db(mag21_p) - db(mag21_t))[pb].mean()) if pb.any() else None,
        "max_power_sum": float(pas.max()),
        "share_freqs_not_passive": float((pas > 1.01).mean()),
        "mean_err_over_noise_floor": float(e.mean() / MESH_NOISE_MEAN),
    }
    return out


def breakdown(pred: np.ndarray, y: np.ndarray, meta: dict) -> dict:
    """Mean complex error by class, metal-fraction bin and number of cuts."""
    e = complex_err(pred, y).reshape(len(y), -1).mean(axis=1)
    groups = {}
    for c in np.unique(meta["class"]):
        groups[f"class={c}"] = e[meta["class"] == c]
    fb = np.clip(((meta["metal_fraction"] - 0.2) / 0.1).astype(int), 0, 7)
    for b in range(8):
        groups[f"metal={20 + 10 * b}-{30 + 10 * b}%"] = e[fb == b]
    nc = meta["n_rects"]
    for lo, hi in ((1, 2), (3, 5), (6, 8), (9, 12)):
        groups[f"cuts={lo}-{hi}"] = e[(nc >= lo) & (nc <= hi)]
    return {k: {"n": int(len(v)), "mean_err": float(v.mean())} for k, v in groups.items() if len(v)}


def nearest_neighbour(train_mask: np.ndarray, train_y: np.ndarray, query_mask: np.ndarray) -> np.ndarray:
    """Baseline: S of the training layout (or its top-bottom flip) with the fewest differing pixels."""
    a = np.concatenate([train_mask, train_mask[:, ::-1, :]]).reshape(2 * len(train_mask), -1).astype(np.float32)
    ya = np.concatenate([train_y, train_y])
    q = query_mask.reshape(len(query_mask), -1).astype(np.float32)
    d = a.sum(1)[None] + q.sum(1)[:, None] - 2 * q @ a.T                    # Hamming distances
    return ya[d.argmin(axis=1)]
