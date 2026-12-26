"""Complex S11 and S21 from the port cavity model's modes, with corrections a network can predict.

physics.port_modes gives every mode k an eigenvalue lam_k and amplitudes a1_k, a2_k at the feeds. Then

    Z_ij = j w mu0 h sum_k a_ik a_jk / (lam_k - k^2 (1 - j / Q_k)),   k^2 = eps (w / c)^2,

S = (Z - Z0)(Z + Z0)^-1, and a length of 50-ohm line at each port turns the phase. S11 and S21 share the
modes, and S is passive for any real amplitudes and lengths as long as every Q_k > 0. Fitted freely to
single layouts, the corrections reach a mean complex error of 0.008 (240 training layouts), below the mesh
noise; a series reactance at each port adds nothing to that.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from surrogate import physics as P

PORT_MM = 0.5                    # line added at each port in the uncorrected model (240 training layouts)
LINE_EPS = 2.9                   # its effective permittivity
N_MODE = 4                       # corrections per mode: frequency, loss, gain at port 1 and at port 2
MODE_SCALE = (0.03, 0.5, 0.2, 0.2)   # one network unit: 3% in frequency; e^0.5 in 1/Q; e^0.2 in amplitude
PORT_SCALE = 0.5                 # and 0.5 mm of line


class ModalS(nn.Module):
    def __init__(self, f_hz: np.ndarray, model: str = "fringe"):
        super().__init__()
        p = P.PORT_MODELS[model]
        w = 2 * np.pi * np.asarray(f_hz, np.float64)
        reg = lambda n, v: self.register_buffer(n, torch.as_tensor(v, dtype=torch.float32), persistent=False)
        reg("k2", (w / P.C0 * P.PIXEL_MM * 1e-3) ** 2 * p["eps"])
        reg("wmu", w * 4e-7 * np.pi * P.SUB_H)
        reg("beta", w / P.C0 * np.sqrt(LINE_EPS) * 1e-3)                    # rad per mm
        reg("mode_scale", MODE_SCALE)
        self.q = p["q"]

    def forward(self, modes, dm=None, dp=None):
        """modes (n, K, 3): lam, a1, a2; dm (n, K, 4) and dp (n, 2): corrections in network units.
        Returns (n, 4, F): Re S11, Im S11, Re S21, Im S21."""
        lam, a1, a2 = modes.unbind(-1)
        g = torch.full_like(lam, 1 / self.q)
        length = torch.full((len(lam), 2), PORT_MM, device=lam.device)
        if dm is not None:
            df, dq, g1, g2 = (dm * self.mode_scale).unbind(-1)
            lam, g, a1, a2 = lam * torch.exp(2 * df), g * torch.exp(dq), a1 * torch.exp(g1), a2 * torch.exp(g2)
        if dp is not None:
            length = length + dp * PORT_SCALE
        den = torch.complex(lam[..., None] - self.k2, self.k2 * g[..., None])        # (n, K, F)
        t = 1j * self.wmu / den
        z11 = (t * (a1 * a1)[..., None]).sum(1)
        z22 = (t * (a2 * a2)[..., None]).sum(1)
        z21 = (t * (a1 * a2)[..., None]).sum(1)
        det = (z11 + P.Z0) * (z22 + P.Z0) - z21 ** 2
        s11 = ((z11 - P.Z0) * (z22 + P.Z0) - z21 ** 2) / det
        s21 = 2 * P.Z0 * z21 / det
        s11 = s11 * torch.exp(-2j * self.beta * length[:, :1])
        s21 = s21 * torch.exp(-1j * self.beta * length.sum(1, keepdim=True))
        return torch.stack([s11.real, s11.imag, s21.real, s21.imag], dim=1)


class ModalCorrection(nn.Module):
    """Predicts the corrections of ModalS, starting at zero. x is a data.Batcher input whose packed last
    channel holds the port cavity curve (n_curve values), then lam, a1, a2 of K modes (port_modes=True).
    The CNN encoder, the curve and all modes give a summary of the layout; one small network, shared by
    the modes, turns the summary and a mode's own numbers into that mode's corrections."""
    N_FEAT = 6

    def __init__(self, encoder: nn.Module, n_enc: int, n_curve: int, f_hz, K: int = P.PORT_K, width: int = 512,
                 latent: int = 256, dropout: float = 0.1):
        super().__init__()
        self.encoder, self.n_curve, self.K, self.phys = encoder, n_curve, K, ModalS(f_hz)
        self.k2_mid = float((2 * np.pi * 3e9 / P.C0 * P.PIXEL_MM * 1e-3) ** 2 * P.PORT_MODELS["fringe"]["eps"])
        self.trunk = nn.Sequential(nn.Linear(n_enc + n_curve + K * self.N_FEAT, width), nn.ReLU(inplace=True),
                                   nn.Dropout(dropout), nn.Linear(width, latent), nn.ReLU(inplace=True))
        self.per_mode = nn.Sequential(nn.Linear(latent + self.N_FEAT, latent), nn.ReLU(inplace=True),
                                      nn.Linear(latent, latent), nn.ReLU(inplace=True), nn.Linear(latent, N_MODE))
        self.per_port = nn.Linear(latent, 2)
        for m in (self.per_mode[-1], self.per_port):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def features(self, modes):
        lam, a1, a2 = modes.unbind(-1)
        f = torch.sqrt(lam / self.k2_mid).clamp(max=5)                      # resonance over 3 GHz
        big = lambda a: torch.log10(a.abs() + 1e-4) + 2                     # typical amplitude 0.01 to 0.1
        near = torch.exp(-((f - 1) / 0.33) ** 2)
        return torch.stack([f - 1, near, big(a1), big(a2), 30 * a1, 30 * a2], dim=-1)

    def corrections(self, x):
        packed = x[:, -1].flatten(1)[:, :self.n_curve + 3 * self.K]
        modes = packed[:, self.n_curve:].view(-1, self.K, 3)
        ft = self.features(modes)
        h = self.trunk(torch.cat([self.encoder(x[:, :-1]).flatten(1), packed[:, :self.n_curve], ft.flatten(1)], 1))
        dm = self.per_mode(torch.cat([h[:, None].expand(-1, self.K, -1), ft], dim=-1))
        return modes, dm, self.per_port(h)

    def forward(self, x):
        return self.phys(*self.corrections(x))
