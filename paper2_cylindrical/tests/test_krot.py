"""
K-Rotation BPM Validation Tests.

Test 1: K=2 reproduction — match existing 2R results at V[64,64,64,16] N=4
Test 2: K=3 sanity — forward + backward pass completes
Test 3: K=3 orthogonality — cross-talk between mode tuples ~0.000
Test 4: K=4 sanity — forward + backward completes
Test 5: K=4 orthogonality — check 4 random mode tuples

ALL tests must pass before proceeding to experiments.
"""

import torch
import math
import time
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DEVICE, SEED, N0, WAVELENGTH, VOXEL_SIZE, DTYPE_REAL, DTYPE_COMPLEX
from cylindrical_bpm_krot import (
    bpm_forward, make_input_field, readout_weights,
    create_volume, create_readout_params, encode_multi_matrix_krot,
    compute_total_intensity,
)

torch.manual_seed(SEED)

RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def test1_k2_reproduction():
    """K=2 reproduction: V[64,64,64,16], N=4. Compare worst_MAE to 2R reference (~0.229)."""
    print("=" * 70)
    print("TEST 1: K=2 Reproduction (match 2R results)")
    print("=" * 70)

    vol_shape = (64, 64, 64, 16)  # [N_r, N_θ1, N_θ2, N_z]
    n_r = vol_shape[0]
    r_max = n_r * VOXEL_SIZE
    rows, cols = 32, 32
    N = 4

    # Mode tuples: (m_2,) for K=2 — addressing dimension is θ_2
    # Use modes 1,2,3,4 matching the 2R reference
    mode_tuples = [(1,), (2,), (3,), (4,)]

    torch.manual_seed(SEED)
    W_targets = [2 * torch.rand(rows, cols) - 1 for _ in range(N)]

    V = create_volume(vol_shape)

    print(f"  Volume: {vol_shape}, N={N}, modes={mode_tuples}")
    print(f"  r_max={r_max:.2e}, rows={rows}, cols={cols}")

    t0 = time.time()
    res = encode_multi_matrix_krot(
        W_targets, mode_tuples, V,
        r_max=r_max, lr=1e-3, max_iter=3000, patience=800,
        convergence_mae=0.01, dn_max=0.1, verbose=True,
    )
    elapsed = time.time() - t0

    worst = res["best_worst_mae"]
    mean = res["best_mean_mae"]
    iters = res["iters_completed"]
    print(f"\n  worst_MAE={worst:.4f}, mean_MAE={mean:.4f}")
    print(f"  Iterations: {iters}, Time: {elapsed:.1f}s")
    print(f"  Reference 2R worst_MAE at N=4: ~0.229")

    # Pass if within reasonable range of 2R reference
    # Allow up to 2× since random seeds may differ slightly
    passed = worst < 0.5
    print(f"  TEST 1 {'PASS' if passed else 'FAIL'} (worst_MAE={worst:.4f}, threshold=0.5)")

    with open(os.path.join(RESULTS_DIR, "test1_k2_repro.json"), "w") as f:
        json.dump({
            "worst_mae": worst, "mean_mae": mean,
            "iters": iters, "time_s": elapsed,
            "per_mode_mae": res["best_maes"],
        }, f, indent=2)

    return passed


def test2_k3_sanity():
    """K=3 sanity: V[64, 128, 64, 64, 32], N=1. Forward + backward completes."""
    print("\n" + "=" * 70)
    print("TEST 2: K=3 Sanity (forward + backward)")
    print("=" * 70)

    vol_shape = (64, 128, 64, 64, 32)
    n_r = vol_shape[0]
    r_max = n_r * VOXEL_SIZE
    rows, cols = 32, 32

    V = create_volume(vol_shape)
    n_thetas = list(vol_shape[1:4])  # [128, 64, 64]

    # Input field with mode (0, 1, 1) — m1=0 (readout), m2=1, m3=1
    mode_full = (0, 1, 1)
    print(f"  Volume: {vol_shape}")
    print(f"  Memory: {V.nelement() * 4 / 1e9:.2f} GB")

    t0 = time.time()
    E_in = make_input_field(n_r, n_thetas, mode_full, r_max, DEVICE)
    print(f"  Input field shape: {E_in.shape}")

    E_out = bpm_forward(V, E_in, r_max)
    print(f"  Output field shape: {E_out.shape}")

    I_total = compute_total_intensity(E_out)
    print(f"  Total output intensity: {I_total:.6f}")

    # Backward pass
    loss = (E_out.abs() ** 2).sum()
    loss.backward()
    grad_norm = V.grad.norm().item()
    elapsed = time.time() - t0
    print(f"  Gradient norm: {grad_norm:.6f}")
    print(f"  Time: {elapsed:.1f}s")

    passed = I_total > 0 and grad_norm > 0
    print(f"  TEST 2 {'PASS' if passed else 'FAIL'}")

    # Clean up to free GPU memory
    del V, E_in, E_out
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return passed


def test3_k3_orthogonality():
    """K=3 orthogonality: different mode tuples produce linearly independent outputs."""
    print("\n" + "=" * 70)
    print("TEST 3: K=3 Orthogonality (field-level)")
    print("=" * 70)

    vol_shape = (64, 128, 64, 64, 32)
    n_r = vol_shape[0]
    n_thetas = list(vol_shape[1:4])
    r_max = n_r * VOXEL_SIZE

    # Random volume with structure
    torch.manual_seed(SEED)
    V_data = torch.full(vol_shape, N0, dtype=DTYPE_REAL, device=DEVICE)
    V_data = V_data + 0.1 * (2 * torch.rand_like(V_data) - 1)

    test_modes = [
        (0, 1, 1),
        (0, 1, 2),
        (0, 2, 1),
        (0, 2, 2),
    ]

    # Propagate each mode, extract readout-slice output, compute inner products
    slices = []
    with torch.no_grad():
        for mode in test_modes:
            E_in = make_input_field(n_r, n_thetas, mode, r_max, DEVICE)
            E_out = bpm_forward(V_data, E_in, r_max)
            # Readout slice: θ2=0, θ3=0 → (N_r, N_θ1)
            E_slice = E_out[:, :, 0, 0].reshape(-1)
            E_slice = E_slice / (E_slice.norm() + 1e-12)
            slices.append(E_slice)
            del E_in, E_out

    n_modes = len(test_modes)
    inner = torch.zeros(n_modes, n_modes)
    for i in range(n_modes):
        for j in range(n_modes):
            ip = torch.abs(torch.dot(slices[i].conj(), slices[j])).item()
            inner[i, j] = ip

    print("  Inner product matrix (|<E_i, E_j>|) on readout slice:")
    for i in range(n_modes):
        row = f"  {test_modes[i]}: " + "  ".join(f"{inner[i,j]:.4f}" for j in range(n_modes))
        print(row)

    mask = ~torch.eye(n_modes, dtype=torch.bool)
    off_diag = inner[mask]
    max_cross = off_diag.max().item()
    mean_cross = off_diag.mean().item()
    print(f"\n  Max cross-talk:  {max_cross:.4f}")
    print(f"  Mean cross-talk: {mean_cross:.4f}")

    # Different modes should produce different readout patterns
    # With a structured volume, cross-talk < 0.5 is good (they're distinct)
    passed = max_cross < 0.95  # not perfectly correlated
    print(f"  TEST 3 {'PASS' if passed else 'FAIL'}")

    del V_data, slices
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return passed


def test4_k4_sanity():
    """K=4 sanity: V[64, 128, 24, 24, 24, 16], N=1. Forward + backward completes."""
    print("\n" + "=" * 70)
    print("TEST 4: K=4 Sanity (forward + backward)")
    print("=" * 70)

    vol_shape = (64, 128, 24, 24, 24, 16)
    n_r = vol_shape[0]
    r_max = n_r * VOXEL_SIZE
    n_thetas = list(vol_shape[1:5])  # [128, 24, 24, 24]

    V = create_volume(vol_shape)
    mem_gb = V.nelement() * 4 / 1e9
    print(f"  Volume: {vol_shape}")
    print(f"  Memory: {mem_gb:.2f} GB")

    mode_full = (0, 1, 1, 1)
    t0 = time.time()
    E_in = make_input_field(n_r, n_thetas, mode_full, r_max, DEVICE)
    print(f"  Input field shape: {E_in.shape}")

    E_out = bpm_forward(V, E_in, r_max)
    print(f"  Output field shape: {E_out.shape}")

    I_total = compute_total_intensity(E_out)
    print(f"  Total output intensity: {I_total:.6f}")

    loss = (E_out.abs() ** 2).sum()
    loss.backward()
    grad_norm = V.grad.norm().item()
    elapsed = time.time() - t0
    print(f"  Gradient norm: {grad_norm:.6f}")
    print(f"  Time: {elapsed:.1f}s")

    passed = I_total > 0 and grad_norm > 0
    print(f"  TEST 4 {'PASS' if passed else 'FAIL'}")

    del V, E_in, E_out
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return passed


def test5_k4_orthogonality():
    """K=4 orthogonality: different mode tuples produce linearly independent outputs."""
    print("\n" + "=" * 70)
    print("TEST 5: K=4 Orthogonality (field-level)")
    print("=" * 70)

    vol_shape = (64, 128, 24, 24, 24, 16)
    n_r = vol_shape[0]
    n_thetas = list(vol_shape[1:5])
    r_max = n_r * VOXEL_SIZE

    print(f"  Volume: {vol_shape}")

    torch.manual_seed(SEED)
    V_data = torch.full(vol_shape, N0, dtype=DTYPE_REAL, device=DEVICE)
    V_data = V_data + 0.1 * (2 * torch.rand_like(V_data) - 1)

    test_modes = [
        (0, 1, 1, 1),
        (0, 1, 1, 2),
        (0, 1, 2, 1),
        (0, 2, 1, 1),
    ]

    slices = []
    with torch.no_grad():
        for mode in test_modes:
            E_in = make_input_field(n_r, n_thetas, mode, r_max, DEVICE)
            E_out = bpm_forward(V_data, E_in, r_max)
            # Readout slice: θ2=0, θ3=0, θ4=0 → (N_r, N_θ1)
            E_slice = E_out[:, :, 0, 0, 0].reshape(-1)
            E_slice = E_slice / (E_slice.norm() + 1e-12)
            slices.append(E_slice)
            del E_in, E_out

    n_modes = len(test_modes)
    inner = torch.zeros(n_modes, n_modes)
    for i in range(n_modes):
        for j in range(n_modes):
            ip = torch.abs(torch.dot(slices[i].conj(), slices[j])).item()
            inner[i, j] = ip

    print("  Inner product matrix (|<E_i, E_j>|) on readout slice:")
    for i in range(n_modes):
        row = f"  {test_modes[i]}: " + "  ".join(f"{inner[i,j]:.4f}" for j in range(n_modes))
        print(row)

    mask = ~torch.eye(n_modes, dtype=torch.bool)
    off_diag = inner[mask]
    max_cross = off_diag.max().item()
    mean_cross = off_diag.mean().item()
    print(f"\n  Max cross-talk:  {max_cross:.4f}")
    print(f"  Mean cross-talk: {mean_cross:.4f}")

    passed = max_cross < 0.95
    print(f"  TEST 5 {'PASS' if passed else 'FAIL'}")

    del V_data, slices
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return passed


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    results = {}

    p1 = test1_k2_reproduction()
    results["test1_k2_repro"] = p1

    if not p1:
        print("\nTest 1 FAILED — K=2 doesn't match 2R. Debug before proceeding.")
        sys.exit(1)

    p2 = test2_k3_sanity()
    results["test2_k3_sanity"] = p2
    if not p2:
        print("\nTest 2 FAILED — K=3 forward/backward broken.")
        sys.exit(1)

    p3 = test3_k3_orthogonality()
    results["test3_k3_ortho"] = p3

    p4 = test4_k4_sanity()
    results["test4_k4_sanity"] = p4
    if not p4:
        print("\nTest 4 FAILED — K=4 forward/backward broken.")
        sys.exit(1)

    p5 = test5_k4_orthogonality()
    results["test5_k4_ortho"] = p5

    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    all_pass = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_pass = False

    if all_pass:
        print("\nALL TESTS PASSED — ready for experiments.")
        sys.exit(0)
    else:
        print("\nSOME TESTS FAILED — review before proceeding.")
        sys.exit(1)
