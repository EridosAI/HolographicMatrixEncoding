"""
H100 K-Rotation Experiment Runner.

Usage:
    python run_h100_krot.py --k_rot=3 --n_matrices=4 --volume_shape 64 128 64 64 32

Runs encoding of N random 32×32 matrices at K-rotation modes in a shared volume.
Saves checkpoint, metrics, and timing data.
"""

import argparse
import itertools
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DEVICE, SEED, N0, VOXEL_SIZE
from cylindrical_bpm_krot import (
    bpm_forward, make_input_field, readout_weights,
    create_volume, create_readout_params, encode_multi_matrix_krot,
)

RESULTS_DIR = None  # Set via --results_dir or RESULTS_DIR env var


def allocate_modes(n_matrices: int, k_addressing: int) -> list[tuple[int, ...]]:
    """Allocate N mode tuples in (K-1)-dimensional addressing space.

    Finds smallest s such that s^(K-1) >= N, then takes first N points
    from the grid {1..s}^(K-1).
    """
    if k_addressing == 1:
        return [(m,) for m in range(1, n_matrices + 1)]

    s = 1
    while s ** k_addressing < n_matrices:
        s += 1

    grid = list(itertools.product(range(1, s + 1), repeat=k_addressing))
    return grid[:n_matrices]


def run_experiment(k_rot: int, n_matrices: int, volume_shape: tuple,
                   results_dir: str = None, max_iter: int = 3000,
                   patience: int = 800, chunk_size_override: int = None,
                   max_wall_seconds: int = 0):
    """Run a single K-rotation encoding experiment."""
    global RESULTS_DIR
    if results_dir:
        RESULTS_DIR = results_dir
    elif RESULTS_DIR is None:
        RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.expanduser("~/results/paper2_multirot/h100"))

    run_id = f"{k_rot}R-N{n_matrices}"
    run_dir = os.path.join(RESULTS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)

    print(f"{'=' * 70}")
    print(f"Experiment: {run_id}")
    print(f"K={k_rot}, N={n_matrices}, Volume={volume_shape}")
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        torch.cuda.reset_peak_memory_stats()
    print(f"{'=' * 70}")

    # Parse volume shape
    n_r = volume_shape[0]
    n_thetas = list(volume_shape[1:k_rot + 1])
    n_z = volume_shape[-1]
    r_max = n_r * VOXEL_SIZE
    rows, cols = 32, 32

    # Addressing dimensions: θ_2 through θ_K (K-1 dimensions)
    k_addressing = k_rot - 1

    # Allocate modes
    mode_tuples = allocate_modes(n_matrices, k_addressing)
    print(f"Mode tuples: {mode_tuples[:10]}{'...' if len(mode_tuples) > 10 else ''}")

    # PPW calculation
    ppw = (n_r * n_thetas[0]) / (rows * cols)
    print(f"PPW (pixels per weight on readout face): {ppw:.1f}")

    # Generate target matrices
    torch.manual_seed(SEED)
    W_targets = [2 * torch.rand(rows, cols) - 1 for _ in range(n_matrices)]

    # Create volume
    V = create_volume(volume_shape)
    vol_mem_gb = V.nelement() * 4 / 1e9
    print(f"Volume memory: {vol_mem_gb:.2f} GB")

    # Chunk size for gradient accumulation
    if chunk_size_override is not None:
        chunk_size = chunk_size_override
    elif k_rot >= 3:
        chunk_size = 1
    elif n_matrices >= 50:
        chunk_size = 10
    else:
        chunk_size = 0

    # Cap max_iter if max_wall_seconds is set (estimate from first iter)
    effective_max_iter = max_iter

    # Run encoding
    t0 = time.time()
    res = encode_multi_matrix_krot(
        W_targets, mode_tuples, V,
        r_max=r_max,
        lr=1e-3,
        max_iter=effective_max_iter,
        patience=patience,
        convergence_mae=0.01,
        dn_max=0.1,
        verbose=True,
        chunk_size=chunk_size,
    )
    wall_time = time.time() - t0

    iters = res["iters_completed"]
    sec_per_iter = wall_time / max(iters, 1)
    worst_mae = res["best_worst_mae"]
    mean_mae = res["best_mean_mae"]
    per_mode_mae = res["best_maes"]

    peak_mem_gb = 0.0
    if torch.cuda.is_available():
        peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9
        total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    print(f"\n{'=' * 70}")
    print(f"RESULTS: {run_id}")
    print(f"  worst_MAE:  {worst_mae:.4f}")
    print(f"  mean_MAE:   {mean_mae:.4f}")
    print(f"  std_MAE:    {torch.tensor(per_mode_mae).std().item():.4f}")
    print(f"  Iterations: {iters}")
    print(f"  Wall time:  {wall_time:.1f}s ({wall_time/60:.1f} min)")
    print(f"  Sec/iter:   {sec_per_iter:.3f}")
    print(f"  Peak GPU:   {peak_mem_gb:.2f} GB")
    print(f"{'=' * 70}")

    # Save metrics
    metrics = {
        "run_id": run_id,
        "k_rot": k_rot,
        "n_matrices": n_matrices,
        "volume_shape": list(volume_shape),
        "worst_mae": worst_mae,
        "mean_mae": mean_mae,
        "std_mae": torch.tensor(per_mode_mae).std().item(),
        "per_mode_mae": per_mode_mae,
        "iters_completed": iters,
        "wall_time_s": wall_time,
        "sec_per_iter": sec_per_iter,
        "peak_gpu_gb": peak_mem_gb,
        "mode_tuples": [list(mt) for mt in mode_tuples],
        "ppw": ppw,
        "rows": rows,
        "cols": cols,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Save timing data
    timing = {
        "run_id": run_id,
        "k_rot": k_rot,
        "n_matrices": n_matrices,
        "wall_time_s": wall_time,
        "iters_completed": iters,
        "sec_per_iter": sec_per_iter,
        "peak_gpu_gb": peak_mem_gb,
    }
    with open(os.path.join(run_dir, "timing.json"), "w") as f:
        json.dump(timing, f, indent=2)

    # Save checkpoint
    # W_readout: re-evaluate to get actual readout matrices
    K = k_rot
    n_thetas_list = list(volume_shape[1:K + 1])
    W_readouts = []
    with torch.no_grad():
        for i, mt in enumerate(mode_tuples):
            full_mode = (0,) + tuple(mt)
            E_in = make_input_field(n_r, n_thetas_list, full_mode, r_max, DEVICE)
            E_out = bpm_forward(V, E_in, r_max)
            # Use fresh readout params (not the optimized ones — they're lost)
            # Actually the encoding function doesn't expose them.
            # Save the volume instead, readout can be recomputed.
            break  # Just need to save volume once

    checkpoint = {
        "volume": V.detach().cpu(),
        "W_intended": torch.stack(W_targets),
        "mode_tuples": mode_tuples,
        "volume_shape": list(volume_shape),
        "k_rot": k_rot,
    }
    torch.save(checkpoint, os.path.join(run_dir, "checkpoint.pt"))

    # Update research log
    log_path = os.path.join(RESULTS_DIR, "research_log.md")
    with open(log_path, "a") as f:
        f.write(f"\n## {run_id}\n")
        f.write(f"- Volume: {list(volume_shape)}\n")
        f.write(f"- worst_MAE: {worst_mae:.4f}, mean_MAE: {mean_mae:.4f}\n")
        f.write(f"- Iterations: {iters}, Wall time: {wall_time:.1f}s\n")
        f.write(f"- Sec/iter: {sec_per_iter:.3f}, Peak GPU: {peak_mem_gb:.2f} GB\n")
        f.write(f"- Mode tuples: {mode_tuples[:5]}{'...' if len(mode_tuples) > 5 else ''}\n\n")

    print(f"Results saved to {run_dir}/")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="K-Rotation BPM Experiment")
    parser.add_argument("--k_rot", type=int, required=True, help="Number of rotational axes")
    parser.add_argument("--n_matrices", type=int, required=True, help="Number of matrices to encode")
    parser.add_argument("--volume_shape", type=int, nargs="+", required=True,
                        help="Volume shape: N_r N_θ1 ... N_θK N_z")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="Override results directory")
    parser.add_argument("--max_iter", type=int, default=3000, help="Max iterations")
    parser.add_argument("--patience", type=int, default=800, help="Early stop patience")
    parser.add_argument("--chunk_size", type=int, default=None,
                        help="Override chunk size for gradient accumulation")
    parser.add_argument("--max_wall_seconds", type=int, default=0,
                        help="Max wall time in seconds (0=unlimited)")
    args = parser.parse_args()

    volume_shape = tuple(args.volume_shape)
    expected_dims = args.k_rot + 2  # N_r + K angular + N_z
    if len(volume_shape) != expected_dims:
        print(f"ERROR: volume_shape has {len(volume_shape)} dims, expected {expected_dims} for K={args.k_rot}")
        sys.exit(1)

    run_experiment(args.k_rot, args.n_matrices, volume_shape,
                   results_dir=args.results_dir,
                   max_iter=args.max_iter,
                   patience=args.patience,
                   chunk_size_override=args.chunk_size,
                   max_wall_seconds=args.max_wall_seconds)
