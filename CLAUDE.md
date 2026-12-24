# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Generates an openEMS dataset of S-parameters (S11, S21, 2 to 4 GHz) for "subtractive-rectangle" layouts: a 30 × 30 mm metal area on RO4835 (εr 3.739, h 0.508 mm) with rectangles cut out, fed by 50 Ω microstrip ports at the middle of the left and right edges. The dataset trains a PyTorch surrogate (not written yet). The plan, M1 measurements and decisions live in a Claude Doc: https://claude.ai/artifact/YYZr3q4T3NjGDzFd4uK63f

Ask the user before pushing or opening a pull request.

## Environments

- openEMS + Python bindings: `~/opt/openEMS/venv/bin/python` (CPU-only openEMS build in `~/opt/openEMS`). No scipy in this venv.
- GPU openEMS (HIP backend, RX 9060 XT): `~/opt/openEMS-hip/bin/openEMS`. Built separately; see `docs/build-openems-hip.md`. The venv's bindings still link the CPU library, so GPU runs go through `--openems-bin` (below).
- PyTorch (ROCm): `~/pytorch/.venv` (has h5py and matplotlib). The `surrogate/` package and `scripts/train_surrogate.py` run here, not in the openEMS venv.

There are no tests or linters. Scripts insert the repo root into `sys.path`, so run them from anywhere with the openEMS venv's python.

## Commands

```
PY=~/opt/openEMS/venv/bin/python
GPU="--engine gpu --exact-endcriteria --openems-bin $HOME/opt/openEMS-hip/bin/openEMS"

# one layout (production settings: GPU, -50 dB stop, substrate loss is the default)
$PY scripts/run_layout.py layouts/m1_example.json --out runs/x $GPU --end-criteria 1e-5

# bare 50-ohm through line (feed checks)
$PY scripts/run_layout.py through --out runs/through $GPU

# CPU instead of GPU: drop $GPU (Python bindings, in-process); --threads N forces N threads
# lossless model: --tan-delta 0 ; finer mesh for convergence checks: --pitch 0.125 --feed-edge 0.5

# generate a sampled set of random layouts
$PY scripts/generate_layouts.py --n 50 --seed 1 --out layouts/some_set   # 1,000 take about 3 min

# simulate a set and measure ring-down (truncation sensitivity), writes summary.csv
$PY scripts/ringdown_study.py layouts/some_set --out runs/some_study \
    --openems-bin ~/opt/openEMS-hip/bin/openEMS --end-criteria 1e-5

# dataset runs: every layout of a set at production settings, resumes, writes summary.csv (pilot: 1,000 layouts, about 7 h)
$PY scripts/run_set.py layouts/pilot --out runs/pilot --openems-bin ~/opt/openEMS-hip/bin/openEMS

# pack a simulated set into one HDF5 file (plan's storage format; data/ is git-ignored)
$PY scripts/pack_hdf5.py layouts/pilot runs/pilot --out data/pilot.h5

# train the option A surrogate (PyTorch venv); about 15 min for the pilot on the GPU. Don't train while openEMS runs.
~/pytorch/.venv/bin/python scripts/train_surrogate.py --data data/pilot.h5 --out runs/surrogate/a0

# predicted vs simulated |S21| of a train_s21db.py run, 12 validation layouts from best to worst (PyTorch venv)
~/pytorch/.venv/bin/python scripts/plot_s21db_pred.py runs/surrogate/c2_map_s0 --data data/two_cut.h5

# Feng et al. pole-residue experiments (PyTorch venv). Step 1: minimum pole pairs per layout, plain and shifted axis
~/pytorch/.venv/bin/python scripts/pole_order_study.py data/two_cut.h5 data/four_cut.h5 data/pilot.h5 --out runs/pole_order
# step 2: Feng's neuro-TF on the two-cut cut parameters (tracking; --mode brute for the fixed-order comparison)
~/pytorch/.venv/bin/python scripts/train_feng.py --data data/two_cut.h5 --out runs/feng/track_s0
# step 3: CNN pole head with per-layout order, existence logits and Hungarian matching
~/pytorch/.venv/bin/python scripts/train_s21db.py --data data/four_cut.h5 --out runs/surrogate/c4_min_s0 \
    --conn --feed-map --poles 8 --pole-order min --fscale 0.3

# mesh convergence: every layout at 0.25 mm and 0.125 mm, writes summary.csv (about 2.5 min per layout; resumes)
$PY scripts/mesh_study.py layouts/mesh_study --out runs/mesh_study \
    --openems-bin ~/opt/openEMS-hip/bin/openEMS --end-criteria 1e-5

# parameter sweep: move each cut's cx, cy, w, h alone by +-1..4 steps from a base layout, plot |S21| per parameter
$PY scripts/make_param_sweep.py --random 4 --seed 0 --step 1 --out layouts/four_cut_sweep   # or --cuts "cx,cy,w,h;..."
$PY scripts/run_set.py layouts/four_cut_sweep --out runs/four_cut_sweep --openems-bin ~/opt/openEMS-hip/bin/openEMS   # 129 layouts, about 1 h
$PY scripts/plot_param_sweep.py layouts/four_cut_sweep runs/four_cut_sweep
```

`run_layout.py` writes `sparams.npz` (f, s11, s21, z_line, mask), `result.json` (timings, mesh, descriptors, settings) and `sparams.png` into `--out`; the openEMS working files go to `--out/sim`. `runs/` is git-ignored.

## Architecture

- `msyn/layout.py`: the fixed design grid (120 × 120 pixels of 0.25 mm, origin at the area centre, x from port 1 to port 2) and the `Cut` type (cx, cy, w, h in mm). `rasterize` turns cuts into a binary metal mask `mask[iy, ix]`, the source of truth for geometry. `mask_to_rects` merges metal runs into few rectangles for openEMS. `descriptors` gives metal fraction, port-to-port connectivity and island count. Layout JSON files are `{"cuts": [{cx, cy, w, h}, ...], ...}`.
- `msyn/generator.py`: random layouts (1 to 12 cuts weighted toward 3 to 8; each cut a block with log-uniform sides 0.5 to 30 mm or, with probability `p_slot` 0.4, a slot 0.25 to 1 mm wide and 2 to 30 mm long), accepted into quotas over metal-fraction bins (8 bins, 20 to 100%; 0 to 20% needs a different generator, not done yet) and three connectivity classes (connected / coupled across gaps of at most 1 mm / isolated; default 60/30/10%), with duplicates and mirror images removed via `mask_key`. `--n-cuts N` gives every layout exactly N cuts, none of them redundant (`layouts/four_cut`: 1,000 layouts, 4 cuts, seed 5, metal fraction from 30% because four cuts rarely fill the 20 to 30% bin; `layouts/two_cut`: the same with 2 cuts, seed 6, about 3 million draws because low-metal coupled layouts are rare; `layouts/three_cut`: 3 cuts, seed 7; `layouts/pilot2`: 1,000 more pilot-style layouts, seed 8, none duplicating a pilot or test layout). Slots and the coupled quota exist so the data covers gap coupling (series gaps, gap-coupled resonators). The `ringdown_study` set predates this generator (old version, `--frac-min 0.4`).
- `layout.port_gap_px`: the connectivity class comes from this. It is the narrowest gap the signal must cross between the feeds, counting only gaps straight across x or y whose edges face each other along at least 1 mm; corner-to-corner proximity does not count. The feed lines count as metal.
- `layout.port_gap_lw`: length / width of that gap (length along the facing edges, width across; sums 1 / width over facing pixel rows with gaps up to 2 mm; weakest link of the best route when several gaps must be crossed; 0 if connected). It ranks coupled layouts by peak |S21| better than gap width (Spearman 0.55 against 0.44, 1,480 layouts). The generator splits the coupled quota into strong (at least `--strong-lw` 12; 43% peak above -20 dB, against 21% of all coupled layouts) and weak (`--weak-share` 0.2). Strong layouts are rare below 40% metal, so sets of 1,000 probably need `--max-tries` above the default 500,000. The committed sets predate this split.
- `layout.corner_contacts`: separate pieces of metal that touch at a corner only. The labels call them unconnected, but openEMS conducts through the corner (median peak |S21| about -1.4 dB). The generator now rejects them. In the older sets 66 of 5,000 layouts have feeds joined this way, and 10 of 500 in `layouts/test`: leave those 10 out when scoring. `train_s21db.py` drops them after the split, always from validation and from training unless `--keep-corner`.
- `msyn/openems_model.py`: `SimConfig` holds every physical and numerical setting. `build(mask, ...)` makes the openEMS model and returns `(fdtd, csx, ports, info)`; `s_params` post-processes. Key points:
  - Mesh: uniform 0.25 mm in the design area by default, so every possible cut edge is a mesh line (`mesh="adaptive"` exists but was rejected in M1: it shifts resonances by about 1%). `pitch` refines the uniform mesh and must divide 0.25 mm.
  - Feed impedance is set by moving the mesh lines at y = ±0.5 mm to `feed_edge` (default ±0.47 mm, giving 50.0 Ω on the 0.25 mm mesh). The right value depends on the pitch: use `--feed-edge 0.5` with `--pitch 0.125`.
  - Ground is the PEC boundary at z = 0; PML on the other five sides. Feeds run 8 mm plus the PML from each x boundary; `s_params` de-embeds the reference planes to the design-area edges (x = ±15 mm) and normalises to 50 Ω.
  - Substrate loss: `tan_delta` 0.0037 is applied as a constant conductivity exact at 3 GHz. Conductors are lossless PEC.
- `scripts/run_layout.py`: CLI around the model. With `--openems-bin` it writes `sim/model.xml` and runs that executable on it (this is how the GPU build is used), then post-processes with the bindings.
- `scripts/ringdown_study.py`: runs a layout set via `run_layout.py` and recomputes S from port signals cut to 75% of the run (never before twice the excitation pulse) as a convergence check.
- `scripts/run_set.py`: production runner for a layout set (GPU, `--exact-endcriteria`, -50 dB); logs failed, timestep-capped and non-passive runs (power sum above 1.01) and goes on. `layouts/pilot` is the M2 pilot set, 1,000 layouts, seed 3.
- `scripts/pack_hdf5.py`: packs a set into HDF5: `name`, `rects` (n, 12, 4: cx, cy, w, h, zero-padded) with `n_rects`, `mask` (np.packbits of the 120 × 120 mask), `S` (complex64, n × 301 × 2: S11, S21; frequencies in `attrs["f_hz"]`) and `meta/*` (class, metal fraction, port gap, islands, timesteps, final energy, passive, capped, ...). File attrs hold the settings, solver version and a hash of the simulation code at pack time. Training should filter on `meta/passive` and `meta/capped`. `layouts/test` is the held-out test set (500 layouts, seed 4): never train or tune on it.
- `scripts/mesh_study.py`: runs a layout set at the production 0.25 mm mesh and a 0.125 mm reference (`--feed-edge 0.5`), same energy stop, and records the complex S difference in 2 to 4 GHz (the mesh part of the label noise floor). `layouts/mesh_study` is 50 layouts from the current generator, seed 2.

- `surrogate/`: the PyTorch surrogate. `data.py` loads packed sets (drops non-passive and capped runs), takes 101 points from 2 to 4 GHz as targets (Re/Im of S11, S21), adds two fixed input channels (port map, normalised x) and does the flips: top-bottom is a full sample; left-right swaps the ports, so S11 becomes the unsimulated S22 and only S21 is trained (S11 loss weight 0). `model.py` has option A `CNNA` (ResNet, 5 stride-2 stages to 4 × 4, MLP head, 7.5 M parameters), `CNNA8`, option A at 8 × 8 (4 stages with max-pooled skips from the 30 × 30 and 15 × 15 stages, 9.8 M), option B `CNNB` (option A's encoder to a 512 latent, LayerNorm; a decoder that takes Fourier features of f and the latent by FiLM, so it evaluates any frequency grid via `at(x, f_hz)`; 8.7 M), option C `PoleResidueHead`/`CNNPR` (a documented negative result, unused) and option D `SetTransformerD` (set transformer on the cut list: two feed tokens plus one token per cut, 1.35 M; fed by `data.RectBatcher`, which does the flips as sign changes of cx and cy). `metrics.py` has the loss (MSE on Re/Im + dB term floored at -40 dB + linear |S| term (`--w-mag`, default 0; use it: MSE alone pulls |S| towards zero where the phase is uncertain) + passivity penalty), the plan's metrics with the revised targets (mean 0.04, per-layout p95 0.15), breakdowns, and the nearest-neighbour baseline.
- `scripts/train_surrogate.py`: trains a surrogate (`--arch` A, A8, B or D; default A) with a fixed by-layout split (`--split-seed`), so ensemble members (`--seed`) and learning-curve runs (`--n-train`) share a validation set; scores the baseline on it; scores the test set only with `--test`.
- `surrogate/feng.py` and `scripts/train_feng.py`: Feng et al. (TMTT 2016) pole-residue neuro-TF for fixed-cut-count sets: clipped cut edges into two small MLPs (poles; residues and constant), targets fitted at the minimum order and raised to a common order by pole splitting guided by the nearest layout in parameter space (`--mode brute` fits all at the highest order instead), trained on the poles then on S21. Same split as `train_s21db.py`, trains and scores `--classes` (default connected), with the median spectrum, the nearest layout in parameter space and the median poles as baselines. `scripts/pole_order_study.py` measures the minimum pole order per layout (and along each track of a sweep set). Results (plan doc, "Feng et al. pole-residue experiments"): connected layouts need a median of 3 pole pairs on every set (tolerance 0.02), and the shifted axis barely changes that; the neuro-TF overfits on two cuts (validation about 9 dB, worse than the median spectrum's 7.3), and its poles are worse than the constant median poles.
- `scripts/train_s21db.py`: |S21| only (floored at -40 dB), same split: option A's CNN (default) or option D (`--arch D`, takes `--conn` but not `--feed-map`); `--target lin` trains on linear |S21| instead of dB, and every run is scored in both. On `four_cut` the CNN with the dB target is best. On `two_cut` the same CNN learns the resonances (connected validation error 3.2 dB against 5.7 dB on `four_cut`, and still improving with more data), so the number of cuts is a main source of difficulty. `three_cut` lies between (4.79 dB at 900 layouts, 0.45 dB per doubling against 0.75 for two cuts and 0.39 for four), so more layouts alone is an expensive route past two cuts. Option A trained for 1,000 epochs (`--epochs 1000`) or twice as wide (`--width 2`) on `four_cut` fits its training layouts better but is no better on validation: the limit is generalisation, not capacity. `--poles 4` (`surrogate/poles.py`) predicts 4 pole pairs and residues of S21, fitted by vector fitting, instead of the curve (4 is the knee of the four-cut fit error: 0.95 dB at 3 pairs, 0.21 at 4, 0.11 at 5; not rechecked for other cut counts); a documented negative result: the fits are good (0.2 dB), but on `four_cut` both networks place validation poles no better than the constant training-median poles (on `two_cut` somewhat better, 200 against 241 MHz, but the curve is still worse than direct prediction). `--pole-match best` (cheapest pole ordering per layout instead of slot by slot) and `--select pole` (best epoch on the validation pole term) did not help either. `--pole-order min` fits each layout with the fewest pairs (up to `--poles`) that reach `--pole-tol` (complex, default 0.02, about the mesh noise floor), gives every slot an existence logit and matches fitted poles to slots by the Hungarian algorithm; `--fscale 0.3` fits and decodes on Feng's shifted axis (2 to 4 GHz to 0.9 to 1.1; the raw numbers of in-band poles are the same either way). On `four_cut` with `--poles 5` it gives 5.88 dB connected (fixed 4 pairs 6.16, direct curve 5.68), with poles worse than a constant guess. `--train-classes` trains on some connectivity classes only and `--select-classes` picks the epoch on them (default: the trained classes); connected-only training matches all 900 layouts for the direct curve, so connected error depends on the number of connected training layouts. Use `--conn --feed-map` (connectivity class and narrowest port gap as constant input channels; maps of the metal joined to each port). Add `--cavity` (the main gain so far): `surrogate/physics.py` solves the cavity model of the metal (eigenmodes of the 2-D Helmholtz equation with open edges, i.e. the Neumann graph Laplacian on the metal pixels; effective permittivity 3.5 and Q 30; the feeds are one-pixel stubs; Q 10 and permittivity 3.4 match openEMS better as a curve alone but train worse, by about 0.2 dB, and links across narrow gaps for coupled layouts were a negative result, off by default), turns the modes' amplitudes at the two feeds into an approximate |S21| curve, and feeds that curve to the CNN head (`CNNA(n_extra=...)`; the batcher packs it into one last channel after the flips, which leave it unchanged). It is all zero when no metal joins the feeds. Curves are cached per layout in `data/cache/` (about 4.5 min per 1,000 new layouts). Connected error: four cuts 5.68 to 3.81 dB, three cuts 4.79 to 3.32, pilot (1 to 12 cuts) 6.39 to 4.27. With the cavity input, data pays again: the pilot gains about 0.5 dB per doubling (450 layouts 4.85, 900 4.27, 1,900 3.79 with `--extra-data data/pilot2.h5`, which adds every layout of another set to training and keeps the `--data` validation split). `--cavity-q2 10` adds a second curve at Q 10 (four cuts 3.69, not clearly better). `--phys geo,width,gap` (path length through the metal from each feed, metal and empty run lengths in x and y as extra maps) gains 0.1 to 0.2 dB alone; on top of the cavity input 0.26 dB on the pilot (4.01), 0.14 dB at 1,900 layouts (3.66 with `--extra-data data/pilot2.h5`, the best so far), and not clearly on three cuts. `--gap-lw` (with `--conn`) adds the gap's length / width as an input: no clear gain (23 Dec 2026, 1,900 layouts, `s21db_gap_{keep,drop,lw}_p<split>_s<seed>`, 3 seeds on split 0 plus splits 1 and 2: strong coupled -0.44 dB, 95% interval -1.05 to 0.09, 27 layouts; connected +0.06, -0.03 to 0.16), so it is off by default. Dropping corner-joined layouts from training changes nothing measurable, but one of them in the validation split (error 25 dB) accounted for most of 1 dB of the coupled error: without the two there it is about 2.0 dB, not 3, so coupled and overall errors from before are not comparable (connected ones are). On coupled layouts the model barely beats the median spectrum of the strong or weak training layouts (split 0: strong 4.3 against 4.7 dB, weak 1.4 against 1.4). `--second-data data/strong_coupled.h5` holds out 20% of another set as a second validation set (`val2`); `--second-train` trains on the rest. `layouts/strong_coupled` (500 layouts, seed 9, all length / width at least 12; 51% peak above -20 dB, none above -3 dB): adding 400 of them to the 1,900 (runs `s21db_strong_{base,more,morelw}_s<seed>`, 24 Dec 2026) changes the error on the 100 held out from 4.49 to 4.28 dB, and to 4.03 with `--gap-lw` as well (median spectrum 4.83); connected stays at 3.7 to 3.8. The predicted curves are nearly flat over frequency, so the coupled resonances are not learned: this needs a physics input for coupling, not mainly more data. Judge it on connected layouts: the median training spectrum per class, with no network, already scores 5.5 dB overall on the pilot.

## Gotchas

- Keep the `fdtd` and `csx` objects returned by `build` alive while using the ports; if they are garbage-collected, `CalcPort` fails with "wrapped C++ object ... has been deleted".
- Always use `--exact-endcriteria` for dataset runs. Without it openEMS checks the stop on a wall-clock schedule, so identical runs stop at different timesteps and give different S.
- The lossless model rings for a very long time (energy swings by 5 to 10 dB, so energy stops fire on dips). With the substrate loss, a -50 dB stop is within 0.020 of a -60 dB run on all 50 study layouts; -40 dB is not enough.
- Run one simulation at a time: parallel CPU runs halve throughput, and the GPU engine is about 7.5 times faster than 6 CPU threads with identical results.
- Voltage and current probe files are sampled half a timestep apart; when truncating them, cut all files to the same sample count, not the same time.
- Surrogate runs vary a lot with `--seed` alone (pilot: validation mean error 0.24 to 0.32, SD 0.04), so compare settings over at least 3 seeds. The default dB loss term (`--w-db 0.1`) keeps the network from fitting its training data (128-layout overfit test 0.106 with it, 0.017 with plain MSE).
