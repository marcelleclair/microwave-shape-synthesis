"""S21 as a few resonances: vector fitting, and a network output that predicts the result.

With s = j f / 3 GHz, S21(s) = d + sum_k [r_k / (s - p_k) + conj(r_k) / (s - conj(p_k))], with
K poles p_k = -sigma_k + j omega_k sorted by omega, complex residues r_k and a real constant d.
Four pole pairs fit S21 of connected four-cut layouts over 2 to 4 GHz to 0.21 dB (mean, floored
at -40 dB). K = 4 is the knee: 3 pairs give 0.95 dB, 5 give 0.11 (200 four-cut layouts); the
lowest of the 4 poles usually lies below the band and shapes the background.

The network predicts 4 K + 1 raw numbers per layout: omega / 0.1 (from 1.0), ln(sigma) (from
ln 0.02), asinh of Re and Im of rho = r / sigma (rho is about the peak height), and d.

Two additions after Feng et al. (IEEE TMTT 64(1), 2016):
  * scale: the band is mapped to s' = j (1 + scale (f / 3 GHz - 1)), so scale 0.3 maps 2 to 4 GHz
    to 0.9 to 1.1 and every pole comes out as a complex pair close to the band (scale 1: the plain
    s = j f / 3 GHz above). Poles and residues are stored in the unscaled units either way
    (omega' = 1 + scale (omega - 1), sigma' = scale sigma, r' = scale r), so the raw numbers of an
    in-band resonance do not depend on scale; only the conjugate partner and the background change.
  * order "min": each layout is fitted with the fewest pole pairs (up to K) that reach a complex
    error tol, and the network gets K slots, each with an existence logit (raw layout
    [omega K, ln sigma K, Re K, Im K, exist K, d], 5 K + 1 numbers). Fitted poles are matched to
    slots per layout by the Hungarian algorithm; unmatched slots are trained towards "absent".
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


def fmap(f_hz, scale: float = 1.0):
    """Normalised (and with scale < 1, shifted) frequency: 1 + scale (f / 3 GHz - 1)."""
    return 1 + scale * (f_hz / F0 - 1)


def to_scaled(p: np.ndarray, r: np.ndarray, scale: float):
    """Poles and residues in unscaled units to the scaled s' axis."""
    return scale * p.real + 1j * (1 + scale * (p.imag - 1)), scale * r


def response(f_hz: np.ndarray, p: np.ndarray, r: np.ndarray, d: float, scale: float = 1.0) -> np.ndarray:
    """S21 (F,) of one set of poles and residues (unscaled units)."""
    s = 1j * fmap(f_hz, scale)
    ps, rs = to_scaled(np.asarray(p), np.asarray(r), scale)
    return d + (rs / (s[:, None] - ps) + rs.conj() / (s[:, None] - ps.conj())).sum(axis=1)


def pole_weight(f_hz: np.ndarray, p: np.ndarray, r: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Each pole's largest contribution to |S21| in the band (K,)."""
    s = 1j * fmap(f_hz, scale)
    ps, rs = to_scaled(np.asarray(p), np.asarray(r), scale)
    return abs(rs / (s[:, None] - ps)).max(axis=0)


def vector_fit(f_hz: np.ndarray, y: np.ndarray, K: int = 4, iters: int = 25, scale: float = 1.0):
    """Fit one complex response; returns (poles (K,), residues (K,), d), the best iterate kept.

    The fit runs on the scaled axis (see fmap); the result is returned in unscaled units."""
    s = 1j * fmap(f_hz, scale)
    sig_lim, om_lim = (scale * SIGMA[0], scale * SIGMA[1]), tuple(fmap(np.array(OMEGA) * F0, scale))
    p = -0.02 * scale + 1j * np.linspace(fmap(0.98 * f_hz[0], scale), fmap(1.02 * f_hz[-1], scale), K)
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
        p = -np.clip(abs(z.real), *sig_lim) + 1j * np.clip(abs(z.imag), *om_lim)  # before the residues
        B = _basis(s, p)
        co = _lstsq(B, y)
        err = np.mean(abs(B @ co - y) ** 2)
        if err < best[0]:
            best = (err, (p, co[:K] + 1j * co[K:2 * K], co[-1]))
    p, r, d = best[1]
    p, r = p.real / scale + 1j * (1 + (p.imag - 1) / scale), r / scale         # back to unscaled units
    order = np.argsort(p.imag)
    return p[order], r[order], d


def fit_min_order(f_hz: np.ndarray, y: np.ndarray, kmax: int, tol: float, scale: float = 1.0, iters: int = 25):
    """The fewest pole pairs (1 to kmax) whose fit reaches a mean complex error of tol.

    Returns (poles, residues, d, error, K); if no K reaches tol, the K with the lowest error."""
    best = None
    for K in range(1, kmax + 1):
        p, r, d = vector_fit(f_hz, y, K, iters, scale)
        err = float(np.mean(abs(response(f_hz, p, r, d, scale) - y)))
        if best is None or err < best[3]:
            best = (p, r, d, err, K)
        if err <= tol:
            return p, r, d, err, K
    return best


def encode(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Poles and residues (unscaled units) to the raw numbers [omega, ln sigma, Re, Im] (4 K,)."""
    sigma = -p.real
    rho = r / sigma
    return np.concatenate([(p.imag - 1) / 0.1, np.log(sigma / 0.02), np.arcsinh(rho.real), np.arcsinh(rho.imag)])


def unpack(raw: np.ndarray, K: int, exist: bool = False):
    """Raw numbers of one layout to (poles, residues, d, existence) in unscaled units, clamped as in decode."""
    omega = np.clip(1 + 0.1 * raw[:K], *OMEGA)
    sigma = 0.02 * np.exp(np.clip(raw[K:2 * K], np.log(SIGMA[0] / 0.02), np.log(SIGMA[1] / 0.02)))
    rho = np.sinh(np.clip(raw[2 * K:4 * K], -6, 6))
    e = 1 / (1 + np.exp(-raw[4 * K:5 * K])) if exist else np.ones(K)
    return -sigma + 1j * omega, sigma * (rho[:K] + 1j * rho[K:]), raw[-1], e


def targets(f_hz: np.ndarray, y: np.ndarray, K: int = 4, scale: float = 1.0, order: str = "fixed",
            tol: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Fit every row of y (n, F); returns the raw targets and weights, both (n, 4 K + 1), or with
    order "min" (n, 5 K + 1) including the existence entries (fitted poles fill the first slots).

    The weight is the pole's largest contribution to S21 in the band, over 0.1 and capped at 1, so
    poles that do not matter to the curve are not taught. Empty slots have weight 0; the existence
    entries and d have weight 1."""
    raw, wt = [], []
    for row in y:
        if order == "min":
            p, r, d, _, k = fit_min_order(f_hz, row, K, tol, scale)
        else:
            (p, r, d), k = vector_fit(f_hz, row, K, scale=scale), K
        x, w = np.zeros((4, K)), np.zeros((4, K))
        x[:, :k] = encode(p, r).reshape(4, k)
        w[:, :k] = np.minimum(pole_weight(f_hz, p, r, scale) / 0.1, 1)
        parts, wparts = [x.ravel()], [w.ravel()]
        if order == "min":
            parts.append(np.arange(K) < k)
            wparts.append(np.ones(K))
        raw.append(np.concatenate(parts + [[d]]))
        wt.append(np.concatenate(wparts + [[1.0]]))
    return np.array(raw, np.float32), np.array(wt, np.float32)


def terms(raw4: torch.Tensor, f_hz: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Raw pole numbers (n, 4 K) to each pole pair's contribution to S21 (n, K, F)."""
    K = raw4.shape[1] // 4
    omega = (1 + 0.1 * raw4[:, :K]).clamp(*OMEGA)
    sigma = 0.02 * torch.exp(raw4[:, K:2 * K].clamp(np.log(SIGMA[0] / 0.02), np.log(SIGMA[1] / 0.02)))
    rho = torch.sinh(raw4[:, 2 * K:4 * K].clamp(-6, 6))
    p = torch.complex(-scale * sigma, 1 + scale * (omega - 1))[..., None]          # (n, K, 1), scaled axis
    r = torch.complex(scale * sigma * rho[:, :K], scale * sigma * rho[:, K:])[..., None]
    s = 1j * fmap(f_hz, scale).to(torch.complex64)
    return r / (s - p) + r.conj() / (s - p.conj())


def decode(raw: torch.Tensor, f_hz: torch.Tensor, scale: float = 1.0, exist: bool = False) -> torch.Tensor:
    """Raw numbers (n, 4 K + 1), or with exist (n, 5 K + 1), to complex S21 (n, F). With exist, each
    pole pair is multiplied by the sigmoid of its existence logit."""
    K = (raw.shape[1] - 1) // (5 if exist else 4)
    t = terms(raw[:, :4 * K], f_hz, scale)
    if exist:
        t = t * torch.sigmoid(raw[:, 4 * K:5 * K])[..., None]
    return raw[:, -1:] + t.sum(dim=1)


def assign(cost: np.ndarray) -> np.ndarray:
    """Hungarian algorithm: the column for each row of cost (n, m), n <= m, at least total cost."""
    n, m = cost.shape
    u, v, p, way = np.zeros(n + 1), np.zeros(m + 1), np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0, free = p[j0], np.flatnonzero(~used[1:]) + 1
            cur = cost[i0 - 1, free - 1] - u[i0] - v[free]
            better = cur < minv[free]
            minv[free[better]], way[free[better]] = cur[better], j0
            j1 = free[np.argmin(minv[free])]
            delta = minv[j1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0], j0 = p[j1], j1
    col = np.zeros(n, int)
    col[p[1:][p[1:] > 0] - 1] = np.flatnonzero(p[1:] > 0)
    return col


def pole_term(out: torch.Tensor, raw: torch.Tensor, wt: torch.Tensor, match: str = "slot", beta: float = 0.1):
    """Weighted smooth L1 between predicted and fitted raw numbers (n, 4 K + 1); returns (sum, weight sum).

    match "slot": predicted pole k against fitted pole k (both sorted by frequency in the targets).
    match "best": per layout, the ordering of the predicted poles that costs least (K! orderings),
    so a prediction is not charged for a pole that changed slot. The weights follow the fitted poles.
    match "hungarian": for order "min" targets (5 K + 1 numbers with existence entries): each fitted
    pole is matched to one predicted slot at least cost (pole term plus the cost of switching the slot
    on), matched slots are trained towards "present" and the rest towards "absent" (BCE)."""
    if match == "hungarian":
        return _hungarian_term(out, raw, wt, beta)
    n, K = out.shape[0], (out.shape[1] - 1) // 4
    perms = torch.tensor(list(itertools.permutations(range(K))) if match == "best" else [list(range(K))],
                         device=out.device)                                          # (m, K)
    P, T, W = (z[:, :4 * K].reshape(n, 4, K) for z in (out, raw, wt))
    cost = (nn.functional.smooth_l1_loss(P[:, :, perms], T[:, :, None, :].expand(-1, -1, len(perms), -1),
                                         beta=beta, reduction="none") * W[:, :, None, :]).sum(dim=(1, 3))   # (n, m)
    d = nn.functional.smooth_l1_loss(out[:, -1], raw[:, -1], beta=beta, reduction="none") * wt[:, -1]
    return cost.min(dim=1).values.sum() + d.sum(), wt.sum()


def _hungarian_term(out, raw, wt, beta):
    n, K = out.shape[0], (out.shape[1] - 1) // 5
    P, T, W = (z[:, :4 * K].reshape(n, 4, K) for z in (out, raw, wt))
    pair = (nn.functional.smooth_l1_loss(P[:, :, None, :].expand(-1, -1, K, -1), T[:, :, :, None].expand(-1, -1, -1, K),
                                         beta=beta, reduction="none") * W[:, :, :, None]).sum(dim=1)   # (n, fitted, slot)
    logit, present = out[:, 4 * K:5 * K], raw[:, 4 * K:5 * K] > 0.5
    bce = nn.functional.binary_cross_entropy_with_logits
    on_cost = bce(logit, torch.ones_like(logit), reduction="none") - bce(logit, torch.zeros_like(logit), reduction="none")
    c = (pair + on_cost[:, None, :]).detach().cpu().numpy()
    A = torch.zeros(n, K, K, device=out.device)                       # A[b, i, j] = 1: fitted pole i -> slot j
    for b, rows in enumerate(present.cpu().numpy()):
        i = np.flatnonzero(rows)
        if len(i):
            A[b, torch.as_tensor(i), torch.as_tensor(assign(c[b, i]))] = 1
    on = A.sum(dim=1)                                                  # (n, K) slots that hold a fitted pole
    d = nn.functional.smooth_l1_loss(out[:, -1], raw[:, -1], beta=beta, reduction="none") * wt[:, -1]
    num = (pair * A).sum() + bce(logit, on, reduction="sum") + d.sum()
    return num, W.sum() + n * K + wt[:, -1].sum()


def curve_units(S: torch.Tensor) -> torch.Tensor:
    """(dB + 20) / 10 of complex S with a soft floor at -40 dB (a hard one has no gradient below it)."""
    return (10 * torch.log10(S.real ** 2 + S.imag ** 2 + FLOOR2) + 20) / DB_SCALE


class PoleNet(nn.Module):
    """A base network with 4 K + 1 outputs, or 5 K + 1 with exist (CNNA or SetTransformerD built with
    n_freq = that count, n_out = 1) and the pole-residue decoder. forward gives |S21| in curve units, (n, 1, F)."""

    def __init__(self, base: nn.Module, f_hz: np.ndarray, start: np.ndarray, scale: float = 1.0, exist: bool = False):
        super().__init__()
        self.base, self.scale, self.exist = base, scale, exist
        self.register_buffer("f", torch.as_tensor(f_hz, dtype=torch.float32))
        last = base.head[-1]
        with torch.no_grad():                                                # start near the typical poles
            last.weight.mul_(0.1)
            last.bias.copy_(torch.as_tensor(start, dtype=torch.float32))

    def raw(self, x):
        return self.base(x)[:, 0]

    def decode(self, raw):
        return decode(raw, self.f, self.scale, self.exist)

    def forward(self, x):
        return curve_units(self.decode(self.raw(x)))[:, None]


def hard_db(units: np.ndarray) -> np.ndarray:
    """curve_units back to dB without its soft floor, which reads 3 dB high at -40 dB."""
    p = 10 ** ((np.asarray(units, np.float64) * DB_SCALE - 20) / 10) - FLOOR2
    return 10 * np.log10(np.maximum(p, 1e-12))


class PoleCorrection(PoleNet):
    """PoleNet whose base predicts a correction to poles and residues it is given: the last 4 K + 1 of
    the base's n_extra values (data.Batcher, port_poles). Starts at zero correction. residue_gain
    multiplies the residue outputs, i.e. their step size under Adam."""

    def __init__(self, base: nn.Module, f_hz: np.ndarray, residue_gain: float = 1.0):
        super().__init__(base, f_hz, np.zeros(base.n_freq, np.float32))
        nn.init.zeros_(base.head[-1].weight)
        K = (base.n_freq - 1) // 4
        gain = torch.ones(base.n_freq)
        gain[2 * K:4 * K] = residue_gain
        self.register_buffer("gain", gain, persistent=False)

    def raw(self, x):
        n = self.base.n_extra
        return x[:, -1].flatten(1)[:, n - self.base.n_freq:n] + self.gain * self.base(x)[:, 0]


class CurveCorrection(nn.Module):
    """A base network that predicts a correction to the dB curve it is given: the last F + 1 of its
    n_extra values are |S21| in dB over 40, then the peak. Starts at zero correction; output (n, 1, F)
    in units of (dB + 20) / 10."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        nn.init.zeros_(base.head[-1].weight)
        nn.init.zeros_(base.head[-1].bias)

    def forward(self, x):
        n = self.base.n_extra
        given = x[:, -1].flatten(1)[:, n - self.base.n_freq - 1:n - 1]
        return ((given * 40 + 20) / DB_SCALE)[:, None] + self.base(x)
