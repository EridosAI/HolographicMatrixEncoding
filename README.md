# Holographic Matrix Encoding

Code and reproduction instructions for two papers on continually-updated wave-optical
substrates for matrix storage.

## What's here

Weight matrices encoded in a shared 3D refractive-index volume by differentiable Beam
Propagation Method (BPM). Each matrix is read out by propagating a coherent plane wave
through the volume at a learned reference angle and recording an intensity slice; new
matrices are added by a targeted update on the volume that preserves previously-encoded
matrices via a `β·‖·‖²` penalty.

This repository covers two complementary studies of the same encoding principle:

- **Paper 1 (Cartesian substrate)** — empirical characterisation: pixels-per-weight
  scaling law, wide-volume vs cubic geometry, 4-bit and ternary quantisation, and
  multi-seed stability of the continual-update loop. Code in
  [`paper1_cartesian/`](paper1_cartesian/).

- **Paper 2 (cylindrical substrate; code released, preprint pending)** — cooperative
  encoding via K-dimensional rotational addressing with modal FFT readout; exact
  Fourier-mode addressing removes Paper 1's capacity cliff, and 64 matrices co-store in
  one four-rotation volume at ~0.01 MAE. Code and reproduction instructions in
  [`paper2_cylindrical/`](paper2_cylindrical/). **See the
  [correction (August 2026)](paper2_correction/) regarding the constructive-cooperation
  claim.**

## Correction (August 2026) — Paper 2

Post-publication audits show that Paper 2's **constructive** cooperation claim —
that adding helper channels improves an existing encoding *below its converged
solo optimum* (Table 5: Phase D, B-50 vs solo) — is not supported once the solo
baseline is fairly tuned (learning-rate grid, restarts, larger budget). The
improvement is attributable to under-optimization of the solo baseline.
**Non-destructive cooperation, all addressing/capacity/aliasing results, and the
multi-channel co-storage demonstrations stand unchanged.** The correction note,
audit summaries, metrics, and figures are in
[`paper2_correction/`](paper2_correction/).

## Papers

- Paper 1: *Holographic Matrix Encoding via Continually-Updated Wave-Optical Substrates* —
  arXiv:XXXX.XXXXX *(link pending hold release)*
- Paper 2: *Cooperative Encoding in Multi-Rotational Wave-Optical Substrates* — code released; preprint pending (arXiv ID TBD)

## Repository structure

```
HolographicMatrixEncoding/
├── LICENSE                  MIT
├── README.md                this file
├── .gitignore
├── requirements.txt         pinned numerical stack
├── paper1_cartesian/        Paper 1 code, multi-seed wrappers, figure scripts
└── paper2_cylindrical/      Paper 2 code (cylindrical/modal-FFT), runners, figure scripts
```

## Quick start

```bash
git clone https://github.com/EridosAI/HolographicMatrixEncoding.git
cd HolographicMatrixEncoding
pip install -r requirements.txt
# Paper 1 reproduction instructions:
cat paper1_cartesian/README.md
```

## Hardware

- **Primary:** NVIDIA RTX 4080 SUPER (16 GB)
- **Larger geometries (Paper 1, wide-volume tail):** NVIDIA H100 (80 GB)

The pipeline is `torch.fft`-based and contains no nondeterministic cuDNN kernels, so
same-`(seed, hardware, software)` runs are bit-identical. Cross-hardware runs
(H100 ↔ RTX 4080) shift the FP arithmetic ordering and reach roughly 5% MAE differences
on the FU-6A endpoint; that is documented in Paper 1.

## Bit reproducibility

The bit-reproducibility claim in Paper 1 holds against the exact stack in
[`requirements.txt`](requirements.txt). Different PyTorch / CUDA / GPU combinations
break bit-identity (numerically close but not bitwise equal). The
`paper1_cartesian/multiseed/reproduce_check.py` and `fu6b_reproduce_check.py` scripts
are the fast bit-identity gates we used before committing to each long sweep — running
them against your own checkpoints is the cleanest way to verify your stack reproduces
ours.

## Citation

```bibtex
@article{dury2026holographic_paper1,
  title   = {Holographic Matrix Encoding via Continually-Updated Wave-Optical Substrates},
  author  = {Dury, Jason},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

A BibTeX entry for Paper 2 will be added when that paper is on arXiv.

## License

MIT — see [`LICENSE`](LICENSE).

## Author

Jason Dury, Crystal Computing / eridos.ai
