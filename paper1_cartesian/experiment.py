"""
Continual update experiment (Component 5).

Runs a long sequence of targeted weight updates and tracks cumulative drift
for the holographic crystal encoding and baselines.
"""

import torch
import json
import os
import time
from config import (
    DEVICE, SEED,
    WEIGHT_ROWS, WEIGHT_COLS,
    NUM_UPDATE_ROUNDS, WEIGHTS_PER_UPDATE,
    N0, DN_MAX, NOISE_SIGMA,
    RESULTS_DIR,
)
from encoding import create_volume, encode_matrix, save_encoding_convergence
from update import targeted_update
from baselines import flat_baseline_update, noisy_baseline_update
from bpm import bpm_forward, readout_weights


def run_experiment(
    num_rounds: int = NUM_UPDATE_ROUNDS,
    k: int = WEIGHTS_PER_UPDATE,
    seed: int = SEED,
    verbose: bool = True,
):
    """Run the full continual update experiment."""
    torch.manual_seed(seed)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    rows, cols = WEIGHT_ROWS, WEIGHT_COLS

    # ── Step 1: Initial random matrix ────────────────────────────────────────
    W0 = torch.rand(rows, cols, device=DEVICE) * 2 - 1  # uniform [-1, 1]

    if verbose:
        print("=" * 60)
        print("Phase 1: Encoding initial matrix")
        print("=" * 60)

    volume, readout_bias, readout_scale, loss_curve = encode_matrix(W0, verbose=verbose)
    save_encoding_convergence(loss_curve)

    # Verify initial readout
    with torch.no_grad():
        E_out = bpm_forward(volume)
        W_read = readout_weights(E_out, readout_bias, readout_scale)
        initial_mae = (W_read - W0.to(DEVICE)).abs().mean().item()
    if verbose:
        print(f"  Initial readout MAE: {initial_mae:.4f}")

    # ── Step 2: Continual update loop ────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print(f"Phase 2: Continual updates ({num_rounds} rounds, k={k})")
        print("=" * 60)

    # Track intended current values for each method
    W_intended_crystal = W0.clone().to(DEVICE)
    W_intended_flat = W0.clone().cpu()
    W_intended_noisy = W0.clone().cpu()

    # Current state for flat/noisy baselines
    W_flat = W0.clone().cpu()
    W_noisy = W0.clone().cpu()

    update_log = []

    for t in range(num_rounds):
        t0 = time.time()

        # Select k random weight positions
        all_positions = [(r, c) for r in range(rows) for c in range(cols)]
        perm = torch.randperm(len(all_positions))[:k]
        changed_indices = [all_positions[p] for p in perm]

        # New random target values
        new_values = torch.rand(k, device=DEVICE) * 2 - 1

        # ── Crystal update ───────────────────────────────────────────────
        with torch.no_grad():
            E_out = bpm_forward(volume)
            W_before_crystal = readout_weights(E_out, readout_bias, readout_scale)

        volume, crystal_metrics = targeted_update(
            volume, changed_indices, new_values, W_before_crystal,
            readout_bias, readout_scale, verbose=False
        )

        # Update intended values
        for idx, (r, c) in enumerate(changed_indices):
            W_intended_crystal[r, c] = new_values[idx]

        # Cumulative fidelity
        with torch.no_grad():
            E_out = bpm_forward(volume)
            W_crystal = readout_weights(E_out, readout_bias, readout_scale)
            cum_mae_crystal = (W_crystal - W_intended_crystal).abs().mean().item()
            max_err_crystal = (W_crystal - W_intended_crystal).abs().max().item()

        # ── Flat baseline ────────────────────────────────────────────────
        W_flat, flat_metrics = flat_baseline_update(
            W_flat, changed_indices, new_values.cpu()
        )
        for idx, (r, c) in enumerate(changed_indices):
            W_intended_flat[r, c] = new_values[idx].item()
        cum_mae_flat = (W_flat - W_intended_flat).abs().mean().item()

        # ── Noisy baseline ───────────────────────────────────────────────
        W_noisy, noisy_metrics = noisy_baseline_update(
            W_noisy, changed_indices, new_values.cpu(), sigma=NOISE_SIGMA
        )
        for idx, (r, c) in enumerate(changed_indices):
            W_intended_noisy[r, c] = new_values[idx].item()
        cum_mae_noisy = (W_noisy - W_intended_noisy).abs().mean().item()

        # ── Voxel stats ─────────────────────────────────────────────────
        with torch.no_grad():
            v_data = volume.detach()
            voxel_stats = {
                "mean": v_data.mean().item(),
                "std": v_data.std().item(),
                "min": v_data.min().item(),
                "max": v_data.max().item(),
            }

        elapsed = time.time() - t0

        round_log = {
            "round": t,
            "changed_indices": changed_indices,
            "crystal": {
                "update_fidelity_mae": crystal_metrics["update_fidelity_mae"],
                "preservation_fidelity_mae": crystal_metrics["preservation_fidelity_mae"],
                "cumulative_fidelity_mae": cum_mae_crystal,
                "max_single_weight_error": max_err_crystal,
                "max_single_weight_drift": crystal_metrics["max_single_weight_drift"],
            },
            "flat": {
                "cumulative_fidelity_mae": cum_mae_flat,
            },
            "noisy": {
                "cumulative_fidelity_mae": cum_mae_noisy,
                "preservation_fidelity_mae": noisy_metrics["preservation_fidelity_mae"],
            },
            "voxel_stats": voxel_stats,
            "elapsed_seconds": elapsed,
        }
        update_log.append(round_log)

        if verbose and (t % 10 == 0 or t == num_rounds - 1):
            print(
                f"  Round {t:3d} | Crystal cum MAE: {cum_mae_crystal:.4f} | "
                f"Noisy cum MAE: {cum_mae_noisy:.4f} | "
                f"Drift: {crystal_metrics['preservation_fidelity_mae']:.4f} | "
                f"{elapsed:.1f}s"
            )

    # ── Save results ─────────────────────────────────────────────────────────
    log_path = os.path.join(RESULTS_DIR, "update_log.json")
    with open(log_path, "w") as f:
        json.dump(update_log, f, indent=2)
    if verbose:
        print(f"\n  Saved update log to {log_path}")

    vol_path = os.path.join(RESULTS_DIR, "final_volume.pt")
    torch.save({
        "volume": volume.detach().cpu(),
        "readout_bias": readout_bias.cpu(),
        "readout_scale": readout_scale.cpu(),
    }, vol_path)
    if verbose:
        print(f"  Saved final volume to {vol_path}")

    return update_log


if __name__ == "__main__":
    log = run_experiment()

    from plotting import plot_fidelity_curves
    plot_fidelity_curves(log)
