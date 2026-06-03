# Paper 1: Holographic Matrix Encoding — Cartesian Substrate

Code and reproduction instructions for **Paper 1**, the Cartesian substrate study:
substrate characterisation, wide-volume geometry, the pixels-per-weight (ppw) scaling
law, and multi-seed stability of the continual-update loop.

> **Paper:** arXiv:XXXX.XXXXX *(link pending hold release)*

## Overview

The forward model is a differentiable Beam Propagation Method (BPM) on a 3D refractive-
index volume `V` (shape `NX × NY × NZ`). Weight matrices are read out by propagating a
plane wave through `V` at a learned reference angle and recording an intensity slice.
The continual-update loop encodes one matrix at a time while preserving previously-encoded
matrices via a β·‖·‖² preservation term.

Paper 1 characterises this substrate empirically: how readout quality scales with the
substrate's pixel budget per weight (ppw), how wide / shallow volumes outperform cubic
ones at fixed cost, and how the continual-update loop stays stable across many rounds.

## Hardware

- **Primary:** NVIDIA RTX 4080 SUPER (16 GB VRAM), CUDA 12.x
- **Larger geometries:** NVIDIA H100 (80 GB) for the largest wide-volume cells

The pipeline is FFT-based (`torch.fft`) and contains no nondeterministic cuDNN kernels,
so same-seed runs on identical hardware are bit-identical. Across hardware
(H100 ↔ RTX 4080) we observe ~5% MAE differences from FP arithmetic ordering;
within-hardware reruns reproduce to ~1e-7.

## Repository contents

```
paper1_cartesian/
├── bpm.py                          # differentiable BPM forward model
├── config.py                       # physical / numerical constants
├── encoding.py                     # joint matrix encoding
├── update.py                       # single-matrix targeted update
├── baselines.py                    # baseline comparisons
├── plotting.py                     # shared plotting helpers
│
├── experiment.py                   # basic experiment driver
├── experiment_phase3.py            # Phase 3 (preservation-loss tuning)
├── experiment_phase4.py            # Phase 4 (canonical continual-update + primitives)
├── phase2_experiment.py            # Phase 2 (early reference-angle sweep)
├── phase2_plotting.py
│
├── run_followup.py                 # FU-* follow-up runs (incl. FU-6A 200-round)
├── run_followup_remaining.py       # trailing FU- cells
├── run_wide_volume.py              # WV-* wide-volume sweeps (incl. WV-4A/B N-scaling)
├── run_quantisation_experiments.py # 4-bit / ternary quantisation runs
├── run_floor_analysis.py           # noise / preservation-floor analysis
│
├── recompute_accuracy.py           # index-based bucket-accuracy recomputation
├── rerun_analysis.py               # scaling-law fit (log-log MAE ~ ppw)
├── r2_wide_volume.py               # R^2 for ppw fit on the wide-volume subset
│
├── plot_phase4.py / _phase4c / _phase4d   # phase 4 figure scripts
├── diag_64x64.py / _dn_sweep / _intended_target   # diagnostic micro-sweeps
│
├── scripts/
│   ├── generate_paper1_figures.py  # multi-panel paper figures from saved runs
│   └── generate_fig1_architecture.py # Fig 1 diagram (SVG/PNG)
│
├── multiseed/                      # seed-parameterised replications
│   ├── replication_core.py         # FU-6A / WV-4 reimplementation, seed-parameterised
│   ├── fu6b_core.py                # FU-6B (128×128 4-bit) seed-parameterised core
│   ├── run_multiseed.py            # FU-6A 200-round single-seed runner
│   ├── run_fu6b_multiseed.py       # FU-6B 200-round single-seed runner
│   ├── n_scaling_wrapper.py        # WV-4A/B N-scaling single-seed runner
│   ├── reproduce_check.py          # quick bit-identity check vs FU-6A checkpoint
│   ├── fu6b_reproduce_check.py     # quick bit-identity check vs FU-6B checkpoint
│   ├── analyze.py                  # FU-6A 5-seed + N-scaling statistics
│   ├── fu6b_analyze.py             # FU-6B 3-seed statistics + plot
│   ├── make_plots.py / make_pdfs.py # trajectory figures (PNG / vector PDF)
│   └── run_all.sh                  # master driver: sequential with one retry
│
├── tests/
│   └── test_bpm.py                 # BPM forward-model unit tests
│
└── paper1.bib                      # paper bibliography
```

## Quick start

From repository root:

```bash
pip install -r ../requirements.txt
cd paper1_cartesian
python -m pytest tests/        # sanity check
```

## Path / environment-variable conventions

Scripts that need to locate the Paper 1 code base, the multi-seed working directory,
or the figures output directory pick them up from environment variables with sensible
defaults derived from `__file__`. Override if you want results / figures to land
elsewhere:

| Variable          | Used by                                         | Default                                 |
|-------------------|-------------------------------------------------|-----------------------------------------|
| `PAPER1_ROOT`     | `multiseed/*` (Python path) and figure scripts | `paper1_cartesian/` (script-relative)   |
| `MULTISEED_ROOT`  | `multiseed/*` (where `*_seed_*/` dirs go)       | the `multiseed/` directory itself       |
| `FIGURES_DIR`     | `multiseed/make_pdfs.py`, `fu6b_analyze.py`     | `<MULTISEED_ROOT>/figures`              |
| `SCALING_CSV`     | `r2_wide_volume.py`                             | `results/followup/scaling_law_data.csv` |

## Reproducing the paper

> The original runs produced large `.pt` checkpoints and per-round CSVs. None of those
> are in the repo — every script writes its own outputs to a freshly-created `results/`
> subtree on the user's machine.

### Core experiments

| Paper element                                 | Command                                                        | Approx. wall-clock |
|-----------------------------------------------|----------------------------------------------------------------|--------------------|
| Phase 4 main runs                             | `python experiment_phase4.py`                                  | ~2–4 h (RTX 4080)  |
| FU-* follow-up sweep                          | `python run_followup.py`                                       | ~12–24 h           |
| Trailing FU- cells                            | `python run_followup_remaining.py`                             | ~6–12 h            |
| Wide-volume sweep (WV-*) — 25-point scaling   | `python run_wide_volume.py`                                    | ~24–48 h; H100 for the largest cells |
| Quantisation (4-bit / ternary)                | `python run_quantisation_experiments.py`                       | ~6–12 h            |
| Noise / preservation floor                    | `python run_floor_analysis.py`                                 | ~2–4 h             |
| Bucket-accuracy recomputation (from ckpts)    | `python recompute_accuracy.py`                                 | minutes            |
| ppw scaling-law fit (full + wide-only)        | `python rerun_analysis.py` then `python r2_wide_volume.py`     | seconds            |

### Multi-seed replication (Paper 1, Section: stability)

| Paper element                                 | Command                                                                                  | Approx. wall-clock |
|-----------------------------------------------|------------------------------------------------------------------------------------------|--------------------|
| FU-6A 5-seed (32×32, 200 rounds, continuous)  | `python multiseed/run_multiseed.py --seed {42,43,44,45,46}`                              | ~2 h / seed → ~10 h total |
| FU-6B 3-seed (128×128, 200 rounds, 4-bit)     | `python multiseed/run_fu6b_multiseed.py --seed {42,43,44}`                               | ~5 h / seed → ~15 h total |
| WV-4 N-scaling per seed (N=2,4 × seed=42–44)  | `python multiseed/n_scaling_wrapper.py --seed S --N N`                                   | ~30 min / cell     |
| Bit-identity gate (before long runs)          | `python multiseed/reproduce_check.py` (FU-6A) / `fu6b_reproduce_check.py` (FU-6B)        | minutes            |
| Master driver (sequential, retry-once)        | `bash multiseed/run_all.sh`                                                              | ~25 h total        |
| Aggregate stats (after runs)                  | `python multiseed/analyze.py` then `python multiseed/fu6b_analyze.py`                    | seconds            |
| Trajectory figures (PNG + vector PDF)         | `python multiseed/make_plots.py` then `python multiseed/make_pdfs.py`                    | seconds            |

### Figure generation (after runs complete)

| Figure                                                 | Script                                            |
|--------------------------------------------------------|---------------------------------------------------|
| Fig 1 — architecture (forward model + update loop)     | `python scripts/generate_fig1_architecture.py`    |
| Figs 2–9 — paper headline figures (panel layouts)      | `python scripts/generate_paper1_figures.py`       |
| Multi-seed trajectory (32×32)                          | `python multiseed/make_pdfs.py`                   |
| Multi-seed trajectory (128×128, 4-bit)                 | `python multiseed/fu6b_analyze.py`                |
| Phase 4 plots (intermediate)                           | `python plot_phase4.py` / `plot_phase4c.py` / `plot_phase4d.py` *(verify against current outputs)* |

Where a mapping is marked *(verify)*, the script is included for completeness but the
exact figure it produces in the final paper has not been re-confirmed during the public
release pass; if you reproduce, treat the headline figure scripts (`generate_paper1_figures.py`,
`make_pdfs.py`, `fu6b_analyze.py`, `generate_fig1_architecture.py`) as authoritative.

## Bit reproducibility

The same `(seed, hardware, software stack)` triple yields bit-identical readouts and
worst-MAE trajectories. Concretely:

- The pipeline uses `torch.fft.fftn` / `ifftn` throughout — no nondeterministic cuDNN
  kernels are invoked, and `torch.use_deterministic_algorithms` is not required for
  the FFT path.
- We deliberately do **not** set CUDA determinism flags in the multi-seed runs: the
  goal there is to characterise the realistic-variance regime, not to suppress it.
- The seed handling is faithful to the originals — `replication_core.py` and
  `fu6b_core.py` reproduce the exact RNG draw order of `run_followup.py::run_group6`,
  including the `numpy.random.default_rng(seed)` call that is created but unused on
  the continuous path, and the `torch.manual_seed(seed + 1000)` switch before the
  per-round update schedule.
- The included `reproduce_check.py` / `fu6b_reproduce_check.py` are the fast bit-
  identity gates we ran before committing to each ~10–15 h sweep; rerunning them
  reproduces the committed FU-6A / FU-6B checkpoints' first few rounds to within the
  GPU floor (0 in our setting; in practice `<5e-3` is the documented gate).
- The exact version stack we ran on is pinned in `../requirements.txt`. Different
  PyTorch versions, CUDA versions, or GPUs change the FP arithmetic ordering and
  break bit-identity; cross-hardware differences (H100 ↔ RTX 4080) reach roughly 5%
  MAE on the FU-6A endpoint.

## Citation

```bibtex
@article{dury2026holographic_paper1,
  title   = {Holographic Matrix Encoding via Continually-Updated Wave-Optical Substrates},
  author  = {Dury, Jason},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

(Replace placeholder ID once the arXiv hold clears.)
