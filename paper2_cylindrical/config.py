"""
Crystal Neural Network — CM3 Configuration
Paper 2 de-risk tests. Volume geometry is parameterised per-test.
"""

import torch

# ── Random seed ──────────────────────────────────────────────────────────────
SEED = 42

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE_REAL = torch.float32
DTYPE_COMPLEX = torch.complex64

# ── Default voxel volume (256×256×32 — Paper 2 standard) ────────────────────
NX = 256
NY = 256
NZ = 32
N0 = 2.2            # background refractive index (LiNbO3)
DN_MAX = 0.005      # max refractive index modulation ±
VOXEL_SIZE = 1e-6   # 1 μm per voxel

# ── BPM forward model ───────────────────────────────────────────────────────
WAVELENGTH = 532e-9         # 532 nm green
DZ = VOXEL_SIZE             # slice spacing = voxel size along z
REFERENCE_ANGLE = 0.0       # on-axis, radians

# ── Weight matrix (defaults — overridden per test) ──────────────────────────
WEIGHT_ROWS = 16
WEIGHT_COLS = 16
NUM_WEIGHTS = WEIGHT_ROWS * WEIGHT_COLS

# ── Readout ──────────────────────────────────────────────────────────────────
READOUT_SCALE = 50.0

# ── Encoding ─────────────────────────────────────────────────────────────────
ENCODE_LR = 1e-3
ENCODE_MAX_ITER = 5000
ENCODE_CONVERGENCE_MAE = 0.01
ENCODE_PATIENCE = 200

# ── Targeted update ──────────────────────────────────────────────────────────
UPDATE_LR = 5e-4
UPDATE_MAX_ITER = 3000
UPDATE_ALPHA = 1.0
UPDATE_BETA = 1.0
UPDATE_CONVERGENCE_MAE = 0.02
UPDATE_PATIENCE = 150

# ── Continual experiment ─────────────────────────────────────────────────────
NUM_UPDATE_ROUNDS = 100
WEIGHTS_PER_UPDATE = 5

# ── Noisy baseline ───────────────────────────────────────────────────────────
NOISE_SIGMA = 0.005

# ── Output paths ─────────────────────────────────────────────────────────────
RESULTS_DIR = "results"
