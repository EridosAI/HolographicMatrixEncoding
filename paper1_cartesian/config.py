"""
Holographic Continual Learning — Phase 1 Configuration
All hyperparameters in one place.
"""

import torch

# ── Random seed ──────────────────────────────────────────────────────────────
SEED = 42

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE_REAL = torch.float32
DTYPE_COMPLEX = torch.complex64

# ── Voxel volume (Component 1) ──────────────────────────────────────────────
NX = 128            # voxels in x
NY = 128            # voxels in y
NZ = 64             # voxels in z (propagation axis)
N0 = 2.2            # background refractive index (LiNbO3)
DN_MAX = 0.005      # max refractive index modulation ±
VOXEL_SIZE = 1e-6   # 1 μm per voxel

# ── BPM forward model (Component 2) ─────────────────────────────────────────
WAVELENGTH = 532e-9         # 532 nm green
DZ = VOXEL_SIZE             # slice spacing = voxel size along z
REFERENCE_ANGLE = 0.0       # on-axis, radians (Phase 1: single angle)

# ── Weight matrix ────────────────────────────────────────────────────────────
WEIGHT_ROWS = 16
WEIGHT_COLS = 16
NUM_WEIGHTS = WEIGHT_ROWS * WEIGHT_COLS  # 256

# ── Readout ──────────────────────────────────────────────────────────────────
READOUT_SCALE = 50.0        # tanh input scale for intensity→weight mapping

# ── Encoding (Component 3) ──────────────────────────────────────────────────
ENCODE_LR = 1e-3
ENCODE_MAX_ITER = 5000
ENCODE_CONVERGENCE_MAE = 0.01   # per-weight MAE target
ENCODE_PATIENCE = 200           # stop if no improvement for this many steps

# ── Targeted update (Component 4) ───────────────────────────────────────────
UPDATE_LR = 5e-4
UPDATE_MAX_ITER = 3000
UPDATE_ALPHA = 1.0      # weight on changed-weight fidelity
UPDATE_BETA = 1.0       # weight on unchanged-weight preservation
UPDATE_CONVERGENCE_MAE = 0.02
UPDATE_PATIENCE = 150

# ── Continual experiment (Component 5) ──────────────────────────────────────
NUM_UPDATE_ROUNDS = 100     # T
WEIGHTS_PER_UPDATE = 5      # k

# ── Noisy baseline ──────────────────────────────────────────────────────────
# σ will be calibrated after first crystal run; placeholder:
NOISE_SIGMA = 0.005

# ── Output paths ─────────────────────────────────────────────────────────────
RESULTS_DIR = "results"
