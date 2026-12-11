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
                 head: int = 512, dropout: float = 0.1):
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
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * side * side, head), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(head, 4 * n_freq))
        self.n_freq = n_freq

    def forward(self, x):
        return self.head(self.encoder(x)).view(-1, 4, self.n_freq)
