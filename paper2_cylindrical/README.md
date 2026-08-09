# Paper 2: Cooperative Encoding — Cylindrical / Multi-Rotational Substrate

> **Correction (August 2026):** the *constructive* cooperation claim (Table 5:
> Phase D helper-addition and B-50 vs solo) is not supported once the solo
> baseline is fairly tuned; see [`../paper2_correction/`](../paper2_correction/)
> for the correction note and audit evidence. Non-destructive cooperation and
> the addressing/capacity/aliasing results are unaffected.


Code and reproduction instructions for **Paper 2**, the cylindrical multi-rotational
study: cooperative encoding, structurally exact Fourier-mode addressing, the modal-FFT
readout required at K ≥ 3, and K-rotational scaling up to 64 matrices co-stored in one
volume.

> **Paper:** arXiv: *[pending — not yet submitted]*
> **Companion (Paper 1):** *Holographic Matrix Encoding via Continually-Updated
> Wave-Optical Substrates* — Zenodo DOI [`10.5281/zenodo.20508629`](https://doi.org/10.5281/zenodo.20508629)
> (concept DOI). See [`../paper1_cartesian/`](../paper1_cartesian/).

## Overview

When several weight matrices are encoded into one shared wave-optical volume, adding
matrices can *improve* rather than degrade per-matrix fidelity — an effect we call
**cooperative encoding**. Paper 1 observed this in Cartesian angle-multiplexed volumes
but hit a hard capacity cliff near N ≈ 12 from approximate Bragg selectivity. Paper 2
reformulates the Beam Propagation Method (BPM) in **cylindrical coordinates**, replacing
approximate Bragg selectivity with **structurally exact angular Fourier-mode
orthogonality** in the addressing scheme, and generalises to **K rotational axes** — a
simulation-native extension giving exponential channel addressing (`s^(K-1)` channels for
`s` modes per axis). We demonstrate **64 32×32 matrices** coexisting in a single
four-rotation volume at **~0.010 MAE** with uniform per-channel fidelity. At K = 2, where
a single matrix encodes poorly (0.554 MAE) because the volume is under-constrained, adding
matrices improves worst-case precision **7×** across the clean range (N = 1 → 50). A
**modal Fourier readout** — projection onto the addressing basis rather than a spatial
slice — is required at K ≥ 3, where a spatial slice discards `1/∏ⱼ N_θⱼ` of the signal
energy. The ~0.01 MAE floor appears solver-limited, not capacity- or dimensionality-limited.

### What "cross-talk" means here (please don't paraphrase it away)

The addressing is **exactly orthogonal by construction**: distinct angular mode tuples are
orthogonal Fourier addresses, so addressing cross-talk is *exact zero*, not "small". The
encoded matrices are **not** independent, however — they all live in one shared volume and
**couple through the encoding inverse problem**. That coupling is not a defect to be
suppressed; it **is** the cooperative effect (constraint diversity in an overparameterised
inverse problem). Avoid "zero cross-talk / independent matrices" phrasings — they
contradict the mechanism.

## Forward model provenance (the thing that gated this release)

The forward model [`cylindrical_bpm_krot.py`](cylindrical_bpm_krot.py) is the **modal-FFT
readout version committed at `e5c0834`** (blob `348c862…`). The readout computes
`torch.fft.fftn` over the addressing axes θ₂…θ_K, indexes the channel's mode tuple, and
normalises by `∏ N_θ`. This is the canonical method.

A deprecated **spatial-slice** readout variant (which discards most of the signal energy at
K ≥ 3 and produced an *artifact*, not the paper's result) is **not** included in this
release. The only spatial slice that remains is the K = 1 / unaddressed fallback inside the
modal readout, where it is exact and intended.

## Hardware

- **NVIDIA RTX 4080 SUPER (16 GB):** sufficient for K ≤ 3 and K = 4 up to N = 8.
- **NVIDIA H100:** required for the **4R-N64 headline** run (≈19.3 GB peak).

The pipeline is FFT-based (`torch.fft`) and contains no nondeterministic cuDNN kernels, so
same-`(seed, hardware, software)` runs are bit-identical; cross-hardware (H100 ↔ RTX 4080)
shifts FP arithmetic ordering. The exact stack is pinned in
[`../requirements.txt`](../requirements.txt).

## Seeds — please read before quoting numbers

The **cooperative-scaling tables (K = 2 / 3 / 4 sweeps, including 4R-N64)** are **single
representative runs at seed 42**. A multi-seed replication of the cylindrical sweeps was
scoped out; these are **not** multi-seed statistics and should not be read with Paper 1's
statistical maturity. Only the **K = 1 mechanism experiments** (orthogonal-vs-random,
helper-channel ablation) are multi-seed (3-seed). This matches the manuscript's
"representative run" framing.

## Repository contents

```
paper2_cylindrical/
├── cylindrical_bpm_krot.py        # forward model — modal-FFT readout (e5c0834, canonical)
├── config.py                      # physical / numerical constants
│
├── run_h100_krot.py               # K-rotation sweep runner (K=2/3/4); emits per_mode_mae
├── run_fix3.py                    # K=3 / K=4 table reproduction (fix3 modal readout)
├── run_4r_n64_h100.py             # 4R-N64 headline run (H100; self-contained)
│
├── fig_style.py                   # shared matplotlib style (identical block, doc text width)
├── regenerate_figures.py          # Fig 3 (2r-curve) + Fig 4 (krot-comparison)
├── regenerate_perchannel_fig.py   # Fig 5 (per-channel MAE distribution / uniformity check)
├── regenerate_carried_figs.py     # Fig 2 (L2-A advantage) + mechanism Figs 6/7 (K=1)
│
├── tests/
│   └── test_krot.py               # forward-model + encoding sanity checks
│
├── paper2.bib                     # bibliography
└── README.md                      # this file
```

Figure 1 (the cylindrical-substrate schematic, panels a/b) is a hand-drawn SVG manuscript
asset, not script-generated, and is intentionally **not** in this code release.

## Quick start

From the repository root:

```bash
pip install -r requirements.txt
cd paper2_cylindrical
python tests/test_krot.py        # forward-model sanity checks (needs a CUDA GPU)
```

## Path / environment-variable conventions

No machine-specific paths are baked in. Scripts resolve modules relative to `__file__`
and read/write data under environment variables with sensible defaults:

| Variable        | Used by                              | Default                                          |
|-----------------|--------------------------------------|--------------------------------------------------|
| `RESULTS_DIR`   | the three run_*.py runners           | `~/results/paper2_cylindrical[/…]`               |
| `DATA_DIR`      | figure scripts (input run outputs)   | `~/results/paper2_cylindrical`                   |
| `RESULTS_ROOT`  | `regenerate_carried_figs.py` input   | `~/results/paper2_cylindrical`                   |
| `FIGURES_DIR`   | all figure scripts (output)          | `./figures` (script-relative)                    |
| `K2_FILE` / `K34_FILE` / `K3_FILE` / `K4_FILE` | per-figure input overrides | derived from `DATA_DIR`        |

## Reproducing the paper

> Runs write their own outputs (checkpoints, `metrics.json`, per-channel arrays) under
> `RESULTS_DIR`; none of that data ships in the repo. Point the figure scripts at those
> outputs via `DATA_DIR`.

### Cooperative-scaling tables and figures

| Paper element                                  | Command                                                            | Hardware / notes             |
|------------------------------------------------|-------------------------------------------------------------------|------------------------------|
| Table 1 — K = 2 sweep (N = 1…50)               | `python run_h100_krot.py --k_rot=2 --n_matrices=N --volume_shape 64 64 64 16` | RTX 4080                     |
| Table 2 — K = 3 sweep (N = 1…100)              | `python run_fix3.py k3`   (or `run_h100_krot.py --k_rot=3 …`)      | RTX 4080                     |
| Table 3 — K = 4 incl. **N = 64**               | `python run_fix3.py k4` (N ≤ 8) **and** `python run_4r_n64_h100.py` (N = 64) | **N = 64 needs H100** (~19.3 GB) |
| Table 4 — K = 2 aliasing (N = 100, 200)        | `python run_h100_krot.py --k_rot=2 --n_matrices=100` (and 200)     | above single-axis capacity   |
| Per-channel uniformity (K=3 N=100 / K=4 N=64)  | emitted as `per_mode_mae` in each run's `metrics.json`; plotted by `regenerate_perchannel_fig.py` | post-hoc (seconds) |
| Fast gate before a long run                    | `python run_fix3.py gate`  (3R-N4 vs table)                       | minutes                      |

`run_fix3.py` reproduces the committed K = 3 / K = 4 worst-MAE numbers, checks each against
the manuscript table (`matches_table_within_10pct`), and reload-verifies the checkpoint.

### Figures (after the runs, or against committed `metrics.json`)

| Figure                                                | Script                                  |
|-------------------------------------------------------|-----------------------------------------|
| Fig 3 — two-rotation cooperative scaling (2r-curve)   | `python regenerate_figures.py`          |
| Fig 4 — cooperative scaling across K (krot-comparison)| `python regenerate_figures.py`          |
| Fig 5 — per-channel MAE distribution / uniformity     | `python regenerate_perchannel_fig.py`   |
| Fig 2 — L2-A cooperative-advantage panels             | `python regenerate_carried_figs.py`     |
| Figs 6 / 7 — K = 1 mechanism (helper ablation, ortho) | `python regenerate_carried_figs.py`     |

Every figure script re-reads its inputs from disk and **asserts the plotted values against
the manuscript tables on each run** (it stops on any mismatch); they restyle, never alter,
the data.

> **Known gap (flagged, not papered over):** the upstream experiment that *produces* the
> Fig 2 advantage data (`paper2_functional/{L2A,L2B}_results.json`) is **not** part of this
> release — only its re-plotting script (`regenerate_carried_figs.py`) is included. Fig 2 is
> therefore *re-plottable from committed results* but not *regenerable from a fresh clone*.
> The K = 2/3/4 cooperative-scaling story (Tables 1–4, Figs 3–5) is fully reproducible from
> the runners here.

## Citation

```bibtex
@article{dury2026cooperative,
  title   = {Cooperative Encoding in Multi-Rotational Wave-Optical Substrates},
  author  = {Dury, Jason},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

(arXiv ID pending submission.) The companion Paper 1 can be cited now via its Zenodo
concept DOI `10.5281/zenodo.20508629`; the `dury2026holographic` entry in
[`paper2.bib`](paper2.bib) carries it.
