"""openEMS model of one subtractive-rectangle layout with two microstrip ports.

Geometry (mm, origin at the design-area centre, z = 0 on the ground plane):
  * RO4835 substrate (er 3.739, h 0.508, tan delta 0.0037 at 3 GHz) over the whole footprint.
  * Ground: the PEC boundary at z = 0.
  * Top metal: zero-thickness PEC from the rasterized mask on the 0.25 mm grid.
  * 50-ohm feeds on the centreline from each x boundary to the design area,
    reference planes de-embedded to the design-area edges (x = -15 and +15).
  * Air above, open: PML on top, on both sides in y and at the feed ends in x.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from msyn import layout as L

C0 = 299_792_458.0
EPS0 = 8.8541878128e-12


@dataclass
class SimConfig:
    eps_r: float = 3.739
    h_sub: float = 0.508
    tan_delta: float = 0.0037       # substrate loss tangent, exact at f_tan (0 = lossless)
    f_tan: float = 3e9              # constant conductivity: tan delta scales as f_tan / f
    f_start: float = 2e9
    f_stop: float = 4e9
    f0: float = 3e9                 # Gaussian pulse centre
    fc: float = 3e9                 # Gaussian pulse half bandwidth (0 to 6 GHz)
    feed_halfwidth_px: int = 2      # feed width = 4 cells = 1.00 mm on the grid
    feed_edge: float | None = 0.47  # grid lines at +-0.5 mm move here: 50.0 ohm feed (M1 test)
    feed_len: float = 8.0           # feed length outside the PML, mm
    feed_pml_res: float = 0.5       # x cell size along the feeds, mm
    margin_y: float = 10.0          # air/substrate margin beside the design area, mm
    res_y_max: float = 1.0          # largest y cell in the margins, mm
    air_above: float = 15.0         # air above the board before the PML, mm
    n_sub_cells: int = 4
    res_air_max: float = 3.7        # about lambda/20 at 4 GHz
    pml_cells: int = 8
    end_criteria: float = 1e-4      # -40 dB energy decay
    max_timesteps: int = 400_000
    mesh: str = "uniform"           # "uniform": every 0.25 mm grid line; "adaptive": cut edges only
    adaptive_max_res: float = 0.75  # largest cell inside the design area for the adaptive mesh
    pitch: float = L.PITCH          # uniform mesh spacing; a divisor of the 0.25 mm layout grid
    ratio: float = 1.4              # mesh grading ratio
    post_freq: np.ndarray = field(
        default_factory=lambda: np.linspace(1.5e9, 4.5e9, 301))


def hammerstad_width(z0: float, eps_r: float, h: float) -> float:
    """Microstrip width for impedance z0 (Hammerstad/Wheeler synthesis), zero thickness."""
    a = z0 / 60 * np.sqrt((eps_r + 1) / 2) + (eps_r - 1) / (eps_r + 1) * (0.23 + 0.11 / eps_r)
    wh = 8 * np.exp(a) / (np.exp(2 * a) - 2)
    if wh > 2:
        b = 377 * np.pi / (2 * z0 * np.sqrt(eps_r))
        wh = 2 / np.pi * (b - 1 - np.log(2 * b - 1)
                          + (eps_r - 1) / (2 * eps_r) * (np.log(b - 1) + 0.39 - 0.61 / eps_r))
    return wh * h


def _design_lines(cfg: SimConfig, mask: np.ndarray | None, axis: int) -> np.ndarray:
    """Mesh lines inside the design area along x (axis 0) or y (axis 1)."""
    from CSXCAD.SmoothMeshLines import SmoothMeshLines
    hw = cfg.feed_halfwidth_px * L.PITCH
    if cfg.mesh == "uniform":                              # every possible cut edge, or finer
        sub = int(round(L.PITCH / cfg.pitch))
        if not np.isclose(sub * cfg.pitch, L.PITCH):
            raise ValueError("pitch must divide the 0.25 mm layout grid")
        idx = np.arange(L.N * sub + 1) / sub
    elif cfg.mesh == "adaptive":
        if mask is None:
            raise ValueError("the adaptive mesh needs the mask")
        m = mask if axis == 1 else mask.T                  # rows run along this axis
        change = np.any(m[1:] != m[:-1], axis=1)           # metal edge between rows i-1 and i
        idx = np.concatenate(([0, L.N], 1 + np.flatnonzero(change)))
        if axis == 1:                                      # feed edges
            idx = np.concatenate((idx, [L.N // 2 - cfg.feed_halfwidth_px, L.N // 2 + cfg.feed_halfwidth_px]))
    else:
        raise ValueError(f"unknown mesh {cfg.mesh!r}")
    lines = L.X0 + L.PITCH * np.unique(idx)
    if cfg.feed_edge is not None:                          # tune the feed impedance
        lines = np.where(np.isclose(np.abs(lines), hw), np.sign(lines) * cfg.feed_edge, lines)
    if cfg.mesh == "adaptive":
        lines = SmoothMeshLines(lines, cfg.adaptive_max_res, ratio=cfg.ratio)
    return np.asarray(lines)


def _extend(design: np.ndarray, end: float, res: float, ratio: float) -> np.ndarray:
    """Grade from the design lines out to +-end with cells up to res, keeping the design lines."""
    from CSXCAD.SmoothMeshLines import SmoothMeshLines
    right = SmoothMeshLines([design[-2], design[-1], end], res, ratio=ratio, check_symmetry=False)
    left = SmoothMeshLines([-end, design[0], design[1]], res, ratio=ratio, check_symmetry=False)
    return np.unique(np.concatenate((left[left < design[0]], design, right[right > design[-1]])))


def build_mesh(cfg: SimConfig, mask: np.ndarray | None = None):
    from CSXCAD.SmoothMeshLines import SmoothMeshLines
    # x: design lines, then feeds; the last pml_cells cells of each feed sit in the PML
    x_end = -L.X0 + cfg.feed_len + cfg.pml_cells * cfg.feed_pml_res
    x = _extend(_design_lines(cfg, mask, 0), x_end, cfg.feed_pml_res, cfg.ratio)

    # y: design lines, graded margins, then uniform PML cells
    y_m = -L.X0 + cfg.margin_y
    y = _extend(_design_lines(cfg, mask, 1), y_m, cfg.res_y_max, cfg.ratio)
    pml_y = y_m + cfg.res_y_max * np.arange(1, cfg.pml_cells + 1)
    y = np.unique(np.concatenate((-pml_y, y, pml_y)))

    # z: cells through the substrate, graded air, PML cells on top
    z_sub = np.linspace(0, cfg.h_sub, cfg.n_sub_cells + 1)
    dz = cfg.h_sub / cfg.n_sub_cells
    z_air_top = cfg.h_sub + cfg.air_above
    z = SmoothMeshLines(np.concatenate((z_sub, [z_sub[-1] + dz, z_air_top])),
                        cfg.res_air_max, ratio=cfg.ratio)
    z = np.unique(np.concatenate((z, z_air_top + cfg.res_air_max * np.arange(1, cfg.pml_cells + 1))))
    return x, y, z


def build(mask: np.ndarray, sim_path: str, cfg: SimConfig | None = None):
    """Return (FDTD, CSX, ports, info) for a metal mask."""
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    cfg = cfg or SimConfig()
    fdtd = openEMS(EndCriteria=cfg.end_criteria, NrTS=cfg.max_timesteps)
    fdtd.SetGaussExcite(cfg.f0, cfg.fc)
    fdtd.SetBoundaryCond(['PML_%d' % cfg.pml_cells] * 4 + ['PEC', 'PML_%d' % cfg.pml_cells])

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)
    x, y, z = build_mesh(cfg, mask)
    grid.SetLines('x', x)
    grid.SetLines('y', y)
    grid.SetLines('z', z)

    kappa = 2 * np.pi * cfg.f_tan * EPS0 * cfg.eps_r * cfg.tan_delta     # S/m
    sub = csx.AddMaterial('RO4835', epsilon=cfg.eps_r, kappa=kappa)
    sub.AddBox([x[0], y[0], 0], [x[-1], y[-1], cfg.h_sub], priority=0)

    pec = csx.AddMetal('PEC')
    rects = L.mask_to_rects(mask)
    for ix0, ix1, iy0, iy1 in rects:
        pec.AddBox([L.X0 + ix0 * L.PITCH, L.X0 + iy0 * L.PITCH, cfg.h_sub],
                   [L.X0 + ix1 * L.PITCH, L.X0 + iy1 * L.PITCH, cfg.h_sub], priority=10)

    hw = cfg.feed_edge if cfg.feed_edge is not None else cfg.feed_halfwidth_px * L.PITCH
    port_len = x[-1] + L.X0                       # boundary to design edge
    exc_shift = cfg.pml_cells * cfg.feed_pml_res + 1.0
    meas_shift = port_len - 3.0                   # probes 3 mm before the design edge
    ports = [
        fdtd.AddMSLPort(1, pec, [x[0], -hw, cfg.h_sub], [L.X0, hw, 0], 'x', 'z',
                        excite=-1, FeedShift=exc_shift, MeasPlaneShift=meas_shift, priority=10),
        fdtd.AddMSLPort(2, pec, [x[-1], -hw, cfg.h_sub], [-L.X0, hw, 0], 'x', 'z',
                        MeasPlaneShift=meas_shift, priority=10),
    ]
    info = {
        "n_cells": int((len(x) - 1) * (len(y) - 1) * (len(z) - 1)),
        "mesh": cfg.mesh,
        "pitch_mm": cfg.pitch if cfg.mesh == "uniform" else None,
        "mesh_lines": [len(x), len(y), len(z)],
        "min_cell_mm": [float(np.diff(v).min()) for v in (x, y, z)],
        "n_metal_boxes": len(rects),
        "tan_delta": cfg.tan_delta,
        "kappa_S_per_m": float(kappa),
        "feed_width_mm": 2 * hw,
        "feed_width_hammerstad_mm": float(hammerstad_width(50, cfg.eps_r, cfg.h_sub)),
        "port_len_mm": float(port_len),
        "domain_mm": [[float(x[0]), float(x[-1])], [float(y[0]), float(y[-1])], [0.0, float(z[-1])]],
    }
    return fdtd, csx, ports, info


def s_params(ports, sim_path: str, cfg: SimConfig, port_len: float, z_ref: float = 50.0):
    """S11 and S21 at cfg.post_freq, referenced to the design-area edges."""
    f = cfg.post_freq
    p1, p2 = ports
    p1.CalcPort(sim_path, f)
    z_line = np.array(p1.Z_ref)                   # extracted line impedance at port 1
    for p in ports:
        p.CalcPort(sim_path, f, ref_impedance=z_ref, ref_plane_shift=port_len)
    s11 = p1.uf_ref / p1.uf_inc
    s21 = p2.uf_ref / p1.uf_inc
    return f, s11, s21, z_line
