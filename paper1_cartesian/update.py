"""
Targeted weight update solver (Component 4).

Given a voxel volume already encoding matrix W, update a subset of weights
to new values while preserving all other weights.
"""

import torch
from config import (
    DEVICE, DTYPE_REAL,
    N0, DN_MAX,
    UPDATE_LR, UPDATE_MAX_ITER, UPDATE_ALPHA, UPDATE_BETA,
    UPDATE_CONVERGENCE_MAE, UPDATE_PATIENCE,
)
from bpm import bpm_forward, readout_weights


def targeted_update(
    volume: torch.Tensor,
    changed_indices: list[tuple[int, int]],
    new_values: torch.Tensor,
    W_old: torch.Tensor,
    readout_bias: torch.Tensor,
    readout_scale: torch.Tensor,
    alpha: float = UPDATE_ALPHA,
    beta: float = UPDATE_BETA,
    lr: float = UPDATE_LR,
    max_iter: int = UPDATE_MAX_ITER,
    convergence_mae: float = UPDATE_CONVERGENCE_MAE,
    patience: int = UPDATE_PATIENCE,
    verbose: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Perform a targeted weight update on the voxel volume.

    Args:
        volume: Current voxel volume [nx, ny, nz] (will be cloned).
        changed_indices: List of (row, col) positions to update.
        new_values: Target values for the changed weights (1D tensor, len=k).
        W_old: Current weight matrix (before update) [rows, cols].
        readout_bias: Fixed readout bias from encoding.
        readout_scale: Fixed readout scale from encoding.
        alpha: Loss weight for changed-weight fidelity.
        beta: Loss weight for unchanged-weight preservation.
        lr: Learning rate.
        max_iter: Max optimisation steps.
        convergence_mae: Target MAE on changed weights.
        patience: Early stopping patience.
        verbose: Print progress.

    Returns:
        volume: Updated voxel volume (detached, clipped).
        metrics: Dict with update fidelity, preservation fidelity, etc.
    """
    V = volume.detach().clone().requires_grad_(True)
    new_values = new_values.to(DEVICE)
    W_old = W_old.to(DEVICE)

    rows, cols = W_old.shape

    # Build masks
    changed_mask = torch.zeros(rows, cols, dtype=torch.bool, device=DEVICE)
    for r, c in changed_indices:
        changed_mask[r, c] = True
    unchanged_mask = ~changed_mask

    W_target_changed = new_values

    optimiser = torch.optim.Adam([V], lr=lr)

    best_total_mae = float("inf")
    steps_without_improvement = 0

    for step in range(max_iter):
        optimiser.zero_grad()

        E_out = bpm_forward(V)
        W_recovered = readout_weights(E_out, readout_bias, readout_scale,
                                      rows=rows, cols=cols)

        loss_changed = torch.nn.functional.mse_loss(
            W_recovered[changed_mask], W_target_changed
        )
        loss_unchanged = torch.nn.functional.mse_loss(
            W_recovered[unchanged_mask], W_old[unchanged_mask]
        )
        loss = alpha * loss_changed + beta * loss_unchanged

        loss.backward()
        optimiser.step()

        with torch.no_grad():
            V.clamp_(N0 - DN_MAX, N0 + DN_MAX)

        with torch.no_grad():
            mae_changed = (W_recovered[changed_mask] - W_target_changed).abs().mean().item()
            mae_unchanged = (W_recovered[unchanged_mask] - W_old[unchanged_mask]).abs().mean().item()
            total_mae = mae_changed + mae_unchanged

        if total_mae < best_total_mae:
            best_total_mae = total_mae
            steps_without_improvement = 0
        else:
            steps_without_improvement += 1

        if verbose and (step % 200 == 0):
            print(f"    Update step {step:5d} | changed MAE: {mae_changed:.4f} | unchanged MAE: {mae_unchanged:.4f}")

        if mae_changed < convergence_mae and steps_without_improvement > 50:
            break

        if steps_without_improvement >= patience:
            break

    # Final readout for metrics
    with torch.no_grad():
        E_out = bpm_forward(V)
        W_final = readout_weights(E_out, readout_bias, readout_scale,
                                  rows=rows, cols=cols)

        update_fidelity = (W_final[changed_mask] - W_target_changed).abs().mean().item()
        preservation_fidelity = (W_final[unchanged_mask] - W_old[unchanged_mask]).abs().mean().item()
        max_drift = (W_final[unchanged_mask] - W_old[unchanged_mask]).abs().max().item()

        W_intended = W_old.clone()
        for idx, (r, c) in enumerate(changed_indices):
            W_intended[r, c] = new_values[idx]
        error_map = (W_final - W_intended).abs()

    metrics = {
        "update_fidelity_mae": update_fidelity,
        "preservation_fidelity_mae": preservation_fidelity,
        "max_single_weight_drift": max_drift,
        "final_loss": loss.item(),
        "steps": step + 1,
        "error_map": error_map.cpu(),
        "W_final": W_final.cpu(),
    }

    V = V.detach().requires_grad_(True)
    return V, metrics
