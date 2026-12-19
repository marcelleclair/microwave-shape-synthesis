"""S21 as a few resonances: vector fitting, and a network output that predicts the result.

With s = j f / 3 GHz, S21(s) = d + sum_k [r_k / (s - p_k) + conj(r_k) / (s - conj(p_k))], with
K poles p_k = -sigma_k + j omega_k sorted by omega, complex residues r_k and a real constant d.
Four pole pairs fit S21 of connected four-cut layouts over 2 to 4 GHz to 0.21 dB (mean, floored
at -40 dB). K = 4 is the knee: 3 pairs give 0.95 dB, 5 give 0.11 (200 four-cut layouts); the
lowest of the 4 poles usually lies below the band and shapes the background.

The network predicts 4 K + 1 raw numbers per layout: omega / 0.1 (from 1.0), ln(sigma) (from
ln 0.02), asinh of Re and Im of rho = r / sigma (rho is about the peak height), and d.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
from torch import nn

F0 = 3e9
SIGMA = (1e-3, 1.0)
OMEGA = (0.05, 2.0)
DB_SCALE, FLOOR2 = 10.0, 1e-4            # curves in units of (dB + 20) / 10, soft floor at -40 dB


def _basis(s, p):
    a, b = 1 / (s[:, None] - p), 1 / (s[:, None] - p.conj())
    return np.concatenate([a + b, 1j * (a - b), np.ones((len(s), 1))], axis=1)   # real coefficients


def _lstsq(A, y):
    A, y = np.concatenate([A.real, A.imag]), np.concatenate([y.real, y.imag])
    norm = np.linalg.norm(A, axis=0) + 1e-30
    return np.linalg.lstsq(A / norm, y, rcond=1e-10)[0] / norm


def vector_fit(f_hz: np.ndarray, y: np.ndarray, K: int = 4, iters: int = 25):
    """Fit one complex response; returns (poles (K,), residues (K,), d), the best iterate kept."""
    s = 1j * f_hz / F0
    p = -0.02 + 1j * np.linspace(0.98 * f_hz[0] / F0, 1.02 * f_hz[-1] / F0, K)
    best = (np.inf, None)
    for _ in range(iters):
        B = _basis(s, p)
        c = _lstsq(np.concatenate([B, -B[:, :-1] * y[:, None]], axis=1), y)[2 * K + 1:]
        A = np.zeros((2 * K, 2 * K))                          # new poles: zeros of 1 + sum c phi
        for k in range(K):
            A[2 * k:2 * k + 2, 2 * k:2 * k + 2] = [[p[k].real, p[k].imag], [-p[k].imag, p[k].real]]
            A[2 * k] -= 2 * np.stack([c[:K], c[K:]], axis=1).ravel()
        z = np.linalg.eigvals(A)
        z = z[np.argsort(abs(z.imag))][::2]                   # one of each conjugate pair
        p = -np.clip(abs(z.real), *SIGMA) + 1j * np.clip(abs(z.imag), *OMEGA)     # before the residues
        B = _basis(s, p)
        co = _lstsq(B, y)
        err = np.mean(abs(B @ co - y) ** 2)
        if err < best[0]:
            best = (err, (p, co[:K] + 1j * co[K:2 * K], co[-1]))
    p, r, d = best[1]
    order = np.argsort(p.imag)
    return p[order], r[order], d


def targets(f_hz: np.ndarray, y: np.ndarray, K: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Fit every row of y (n, F); returns the raw targets (n, 4 K + 1) and weights of the same shape.

    The weight is the pole's largest contribution to S21 in the band, over 0.1 and capped at 1, so
    poles that do not matter to the curve are not taught."""
    s, raw, wt = 1j * f_hz / F0, [], []
    for row in y:
        p, r, d = vector_fit(f_hz, row, K)
        sigma = -p.real
        rho = r / sigma
        raw.append(np.concatenate([(p.imag - 1) / 0.1, np.log(sigma / 0.02),
                                   np.arcsinh(rho.real), np.arcsinh(rho.imag), [d]]))
        w = np.minimum(abs(r / (s[:, None] - p)).max(axis=0) / 0.1, 1)
        wt.append(np.concatenate([np.tile(w, 4), [1.0]]))
    return np.array(raw, np.float32), np.array(wt, np.float32)


def decode(raw: torch.Tensor, f_hz: torch.Tensor) -> torch.Tensor:
    """Raw numbers (n, 4 K + 1) to complex S21 (n, F)."""
    K = (raw.shape[1] - 1) // 4
    omega = (1 + 0.1 * raw[:, :K]).clamp(*OMEGA)
    sigma = 0.02 * torch.exp(raw[:, K:2 * K].clamp(np.log(SIGMA[0] / 0.02), np.log(SIGMA[1] / 0.02)))
    rho = torch.sinh(raw[:, 2 * K:4 * K].clamp(-6, 6))
    p = torch.complex(-sigma, omega)[..., None]                              # (n, K, 1)
    r = torch.complex(sigma * rho[:, :K], sigma * rho[:, K:])[..., None]
    s = 1j * (f_hz / F0).to(torch.complex64)
    return raw[:, -1:] + (r / (s - p) + r.conj() / (s - p.conj())).sum(dim=1)


def pole_term(out: torch.Tensor, raw: torch.Tensor, wt: torch.Tensor, match: str = "slot", beta: float = 0.1):
    """Weighted smooth L1 between predicted and fitted raw numbers (n, 4 K + 1); returns (sum, weight sum).

    match "slot": predicted pole k against fitted pole k (both sorted by frequency in the targets).
    match "best": per layout, the ordering of the predicted poles that costs least (K! orderings),
    so a prediction is not charged for a pole that changed slot. The weights follow the fitted poles."""
    n, K = out.shape[0], (out.shape[1] - 1) // 4
    perms = torch.tensor(list(itertools.permutations(range(K))) if match == "best" else [list(range(K))],
                         device=out.device)                                          # (m, K)
    P, T, W = (z[:, :4 * K].reshape(n, 4, K) for z in (out, raw, wt))
    cost = (nn.functional.smooth_l1_loss(P[:, :, perms], T[:, :, None, :].expand(-1, -1, len(perms), -1),
                                         beta=beta, reduction="none") * W[:, :, None, :]).sum(dim=(1, 3))   # (n, m)
    d = nn.functional.smooth_l1_loss(out[:, -1], raw[:, -1], beta=beta, reduction="none") * wt[:, -1]
    return cost.min(dim=1).values.sum() + d.sum(), wt.sum()


def curve_units(S: torch.Tensor) -> torch.Tensor:
    """(dB + 20) / 10 of complex S with a soft floor at -40 dB (a hard one has no gradient below it)."""
    return (10 * torch.log10(S.real ** 2 + S.imag ** 2 + FLOOR2) + 20) / DB_SCALE


class PoleNet(nn.Module):
    """A base network with 4 K + 1 outputs (CNNA or SetTransformerD built with n_freq = 4 K + 1,
    n_out = 1) and the pole-residue decoder. forward gives |S21| in curve units, (n, 1, F)."""

    def __init__(self, base: nn.Module, f_hz: np.ndarray, start: np.ndarray):
        super().__init__()
        self.base = base
        self.register_buffer("f", torch.as_tensor(f_hz, dtype=torch.float32))
        last = base.head[-1]
        with torch.no_grad():                                                # start near the typical poles
            last.weight.mul_(0.1)
            last.bias.copy_(torch.as_tensor(start, dtype=torch.float32))

    def raw(self, x):
        return self.base(x)[:, 0]

    def forward(self, x):
        return curve_units(decode(self.raw(x), self.f))[:, None]
