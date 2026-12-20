"""Option A: ResNet-style CNN encoder and an MLP head to S on a fixed frequency grid.

Five stride-2 stages take 120 x 120 to 4 x 4, so the last stage sees the whole
30 mm area. The head flattens instead of pooling, keeping where features are.
About 6 M parameters with the defaults.
"""
from __future__ import annotations

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        self.skip = (nn.Identity() if stride == 1 and c_in == c_out else
                     nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class CNNA(nn.Module):
    def __init__(self, n_freq: int = 101, in_ch: int = 3, widths=(32, 64, 128, 256, 256),
                 head: int = 512, dropout: float = 0.1, n_out: int = 4, n_extra: int = 0):
        """With n_extra, the input carries one more channel after the in_ch image channels: its first
        n_extra values (flattened) are a vector, such as the cavity-model curve of data.Batcher, that
        skips the convolutions and joins the head's input."""
        super().__init__()
        layers = [nn.Conv2d(in_ch, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]),
                  nn.ReLU(inplace=True)]
        c = widths[0]
        for w in widths:
            layers += [Block(c, w, stride=2), Block(w, w)]
            c = w
        self.encoder = nn.Sequential(*layers)
        side = 120
        for _ in widths:
            side = (side + 1) // 2                     # 120 -> 60 -> 30 -> 15 -> 8 -> 4
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * side * side + n_extra, head), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(head, n_out * n_freq))
        self.n_freq, self.n_out, self.n_extra = n_freq, n_out, n_extra

    def forward(self, x):
        if self.n_extra:
            extra = x[:, -1].flatten(1)[:, :self.n_extra]
            h = torch.cat([self.encoder(x[:, :-1]).flatten(1), extra], dim=1)
            return self.head[1:](h).view(-1, self.n_out, self.n_freq)
        return self.head(self.encoder(x)).view(-1, self.n_out, self.n_freq)


class PoleResidueHead(nn.Module):
    """Turns a feature vector into S11 and S21 as a sum of resonant terms.

    With s = j f / f0 (f0 = 3 GHz), for each output m (S11, S21):
        S_m(s) = exp(-s tau_m) * (d_m + sum_k [r_mk / (s - p_k) + conj(r_mk) / (s - conj(p_k))])
    The K poles p_k = -sigma_k + j omega_k are shared by both outputs (a two-port's
    responses have the same natural frequencies); residues, constants and delays are
    per output. Residues are r = sigma * rho, so rho is the height of a resonance's
    peak and stays of order 1. Returns (n, 4, F): Re S11, Im S11, Re S21, Im S21.

    Negative result (Dec 2026, pilot data): the form itself fits the data well (10 pole
    pairs fitted directly per layout, no network: mean complex error 0.0095 on 128
    layouts, half the mesh noise floor; 20 pairs: 0.0065). But behind option A's
    encoder it trains worse than the direct 4 x F output: 128-layout overfit test
    (8,000 steps, batch 32, no augmentation, no weight decay) 0.172 against 0.106,
    with loss spikes. Likely causes: the arbitrary assignment of resonances to pole
    slots, and the encoder (both heads stall above 0.1). Kept for reference; not used.
    """

    def __init__(self, c_in: int, f_hz, n_poles: int = 10, f0: float = 3e9,
                 omega=(0.2, 2.0), sigma=(1e-3, 1.0), tau_max: float = 20.0):
        super().__init__()
        self.K, self.omega, self.tau_max = n_poles, omega, tau_max
        self.log_sigma = (float(torch.log(torch.tensor(sigma[0]))), float(torch.log(torch.tensor(sigma[1]))))
        self.register_buffer("w", torch.as_tensor(f_hz, dtype=torch.float32) / f0)      # (F,)
        # per sample: omega (K), sigma (K), rho Re/Im (2 x K x 2), d Re/Im (2 x 2), tau (2)
        self.n_out = 2 * n_poles + 4 * n_poles + 4 + 2
        self.lin = nn.Linear(c_in, self.n_out)
        with torch.no_grad():
            self.lin.weight.mul_(0.1)
            b = torch.zeros(self.n_out)
            # poles start spread evenly over 1.5 to 4.5 GHz, moderately damped
            w0 = torch.linspace(0.5, 1.5, n_poles)
            u = (w0 - omega[0]) / (omega[1] - omega[0])
            b[:n_poles] = torch.log(u / (1 - u))
            b[n_poles:2 * n_poles] = -1.0
            b[-2:] = -1.5                                                               # tau about 3.6
            self.lin.bias.copy_(b)

    def forward(self, h):
        return self.decode(self.lin(h))

    def decode(self, o):
        """Raw parameters (n, n_out) to S (n, 4, F)."""
        K = self.K
        omega = self.omega[0] + (self.omega[1] - self.omega[0]) * torch.sigmoid(o[:, :K])
        lo, hi = self.log_sigma
        sigma = torch.exp(lo + (hi - lo) * torch.sigmoid(o[:, K:2 * K]))
        rho = o[:, 2 * K:6 * K].view(-1, 2, K, 2)
        d = o[:, 6 * K:6 * K + 4].view(-1, 2, 2)
        tau = self.tau_max * torch.sigmoid(o[:, -2:])                                   # (n, 2)

        s = 1j * self.w.to(torch.complex64)                                             # (F,)
        p = torch.complex(-sigma, omega)                                                # (n, K)
        r = sigma[:, None] * torch.complex(rho[..., 0], rho[..., 1])                    # (n, 2, K)
        sp = s[None, None, :] - p[:, :, None]                                           # (n, K, F)
        spc = s[None, None, :] - p.conj()[:, :, None]
        terms = r[..., None] / sp[:, None] + r.conj()[..., None] / spc[:, None]         # (n, 2, K, F)
        S = torch.complex(d[..., 0], d[..., 1])[..., None] + terms.sum(2)               # (n, 2, F)
        S = S * torch.exp(-s[None, None, :] * tau[..., None])
        return torch.stack([S[:, 0].real, S[:, 0].imag, S[:, 1].real, S[:, 1].imag], dim=1)


class CNNPR(nn.Module):
    """Option A's encoder with the pole-residue head instead of the direct 4 x F output.
    Negative result, see PoleResidueHead."""

    def __init__(self, f_hz, n_poles: int = 10, in_ch: int = 3, widths=(32, 64, 128, 256, 256),
                 head: int = 512, dropout: float = 0.1):
        super().__init__()
        base = CNNA(n_freq=len(f_hz), in_ch=in_ch, widths=widths, head=head, dropout=dropout)
        self.encoder = base.encoder
        self.mlp = nn.Sequential(*list(base.head.children())[:-1])                      # up to the 512 features
        self.out = PoleResidueHead(head, f_hz, n_poles)
        self.n_freq = len(f_hz)

    def forward(self, x):
        return self.out(self.mlp(self.encoder(x)))


class CNNA8(nn.Module):
    """Option A at 8 x 8: like option A but stops at 8 x 8 and adds skips from the finer stages.

    Four stride-2 stages take 120 x 120 to 8 x 8 (60, 30, 15, 8). The 30 x 30 and
    15 x 15 features go through a 1 x 1 convolution and adaptive max pooling to 8 x 8
    (max, not average, so a narrow slot is not averaged away) and are joined to the
    deepest features. Two residual blocks at 8 x 8 mix them across the area, a 1 x 1
    convolution reduces to `reduce` channels, and the direct MLP head of option A
    gives the 4 x F output.
    """

    def __init__(self, n_freq: int = 101, in_ch: int = 3, widths=(32, 64, 128, 256), skip_ch: int = 32,
                 reduce: int = 128, head: int = 512, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]),
                                  nn.ReLU(inplace=True))
        stages, c = [], widths[0]
        for w in widths:
            stages.append(nn.Sequential(Block(c, w, stride=2), Block(w, w)))
            c = w
        self.stages = nn.ModuleList(stages)
        side = 120
        for _ in widths:
            side = (side + 1) // 2                     # 120 -> 60 -> 30 -> 15 -> 8
        self.side = side
        self.skips = nn.ModuleList([
            nn.Sequential(nn.Conv2d(widths[i], skip_ch, 1, bias=False), nn.BatchNorm2d(skip_ch),
                          nn.ReLU(inplace=True), nn.AdaptiveMaxPool2d(side))
            for i in (1, 2)])                          # the 30 x 30 and 15 x 15 stages
        c_cat = widths[-1] + 2 * skip_ch
        self.fuse = nn.Sequential(Block(c_cat, widths[-1]), Block(widths[-1], widths[-1]),
                                  nn.Conv2d(widths[-1], reduce, 1, bias=False), nn.BatchNorm2d(reduce),
                                  nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(reduce * side * side, head), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(head, 4 * n_freq))
        self.n_freq = n_freq

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for st in self.stages:
            x = st(x)
            feats.append(x)
        x = torch.cat([x, self.skips[0](feats[1]), self.skips[1](feats[2])], dim=1)
        return self.head(self.fuse(x)).view(-1, 4, self.n_freq)


class SetTransformerD(nn.Module):
    """Option D: a set transformer on the cut list.

    Input x = (tokens, pad) from data.rect_tokens: two feed tokens and up to 12 cut tokens
    (edges, centre, size, log size, cut/feed flag); pad marks unused slots. Self-attention
    without positional encoding, so the order of the cuts does not matter; the network has
    to learn the overlap logic (where cuts merge) itself. Pooling by attention with `seeds`
    learned queries, then an MLP head to the 4 x F output as in option A.
    """

    def __init__(self, n_freq: int = 101, n_feat: int = 11, d: int = 128, heads: int = 8, layers: int = 4,
                 seeds: int = 4, head: int = 512, dropout: float = 0.1, n_out: int = 4):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_feat, d), nn.ReLU(inplace=True), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.seeds = nn.Parameter(torch.randn(1, seeds, d) * d ** -0.5)
        self.pool = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(nn.Linear(seeds * d, head), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(head, n_out * n_freq))
        self.n_freq, self.n_out = n_freq, n_out

    def forward(self, x):
        tok, pad = x
        h = self.norm(self.encoder(self.embed(tok), src_key_padding_mask=pad))
        q = self.seeds.expand(len(tok), -1, -1)
        z, _ = self.pool(q, h, h, key_padding_mask=pad, need_weights=False)
        return self.head(z.flatten(1)).view(-1, self.n_out, self.n_freq)


class FiLMLayer(nn.Module):
    """Linear, LayerNorm, then a per-layout scale and shift from the latent, then ReLU.

    The scale is 1 + tanh(g), bounded to 0..2: with an unbounded scale and no
    normalisation the first version diverged at the learning-rate peak (loss 95 at
    epoch 18) and collapsed to a constant prediction.
    """

    def __init__(self, c_in: int, c_out: int, latent: int):
        super().__init__()
        self.lin = nn.Linear(c_in, c_out)
        self.norm = nn.LayerNorm(c_out, elementwise_affine=False)
        self.film = nn.Linear(latent, 2 * c_out)
        nn.init.zeros_(self.film.weight)               # starts as a plain MLP: scale 1, shift 0
        nn.init.zeros_(self.film.bias)

    def forward(self, h, z):
        g, b = self.film(z).chunk(2, dim=-1)           # (n, 1, c_out) each
        return torch.relu(self.norm(self.lin(h)) * (1 + torch.tanh(g)) + b)


class CNNB(nn.Module):
    """Option B: option A's encoder and a frequency-conditioned decoder.

    The encoder (five stride-2 stages to 4 x 4, flattened, one linear layer) gives a
    latent z per layout. The decoder maps one frequency at a time to Re/Im of S11 and
    S21: f is normalised to u = (f - 3 GHz) / 1 GHz (-1..1 over the band) and encoded
    as u plus sin/cos(pi 2^k u) for k = 0..n_oct-1 (the finest period is 2 GHz / 2^(n_oct-1),
    62.5 MHz with n_oct 6); z enters every decoder layer by FiLM and also by
    concatenation with the frequency features at the input.

    forward(x) evaluates the decoder on the training grid f_hz and returns (n, 4, F)
    like option A; at(x, f_hz) evaluates any grid (the encoder runs once per layout).
    """

    def __init__(self, n_freq: int = 101, f_hz=None, in_ch: int = 3, widths=(32, 64, 128, 256, 256),
                 latent: int = 512, dec: int = 256, dec_layers: int = 4, n_oct: int = 6,
                 dropout: float = 0.1, f0: float = 3e9, f_scale: float = 1e9):
        super().__init__()
        base = CNNA(n_freq=n_freq, in_ch=in_ch, widths=widths, head=latent, dropout=dropout)
        self.encoder = base.encoder
        self.to_latent = nn.Sequential(*list(base.head.children())[:-1],    # flatten, linear, ReLU, dropout
                                       nn.LayerNorm(latent))
        if f_hz is None:
            f_hz = torch.linspace(2e9, 4e9, n_freq)
        self.register_buffer("f_hz", torch.as_tensor(f_hz, dtype=torch.float32))
        self.register_buffer("octaves", torch.pi * 2.0 ** torch.arange(n_oct, dtype=torch.float32))
        self.f0, self.f_scale = f0, f_scale
        c_f = 1 + 2 * n_oct
        self.layers = nn.ModuleList([FiLMLayer(c_f + latent, dec, latent)] +
                                    [FiLMLayer(dec, dec, latent) for _ in range(dec_layers - 1)])
        self.out = nn.Linear(dec, 4)
        self.n_freq = n_freq

    def freq_features(self, f_hz: torch.Tensor) -> torch.Tensor:
        u = ((f_hz - self.f0) / self.f_scale)[:, None]                       # (F, 1)
        a = u * self.octaves                                                 # (F, n_oct)
        return torch.cat([u, torch.sin(a), torch.cos(a)], dim=1)             # (F, 1 + 2 n_oct)

    def encode(self, x):
        return self.to_latent(self.encoder(x))                               # (n, latent)

    def decode(self, z, f_hz):
        n, F = len(z), len(f_hz)
        ff = self.freq_features(f_hz.to(z.device, torch.float32))
        zz = z[:, None, :]                                                   # (n, 1, latent)
        h = torch.cat([ff.expand(n, -1, -1), zz.expand(-1, F, -1)], dim=-1)  # (n, F, c_f + latent)
        for layer in self.layers:
            h = layer(h, zz)
        return self.out(h).transpose(1, 2)                                   # (n, 4, F)

    def at(self, x, f_hz):
        return self.decode(self.encode(x), torch.as_tensor(f_hz))

    def forward(self, x):
        return self.decode(self.encode(x), self.f_hz)
