"""
Flat matrix baselines for comparison with holographic encoding.

Baseline 1: Direct assignment (zero drift — trivial reference).
Baseline 2: Assignment + Gaussian noise on unchanged weights.
"""

import torch
from config import NOISE_SIGMA, WEIGHT_ROWS, WEIGHT_COLS


def flat_baseline_update(
    W: torch.Tensor,
    changed_indices: list[tuple[int, int]],
    new_values: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    """Flat matrix baseline: direct assignment, zero drift.

    Returns:
        W_new: Updated weight matrix.
        metrics: Same format as crystal update metrics.
    """
    W_new = W.clone()
    for idx, (r, c) in enumerate(changed_indices):
        W_new[r, c] = new_values[idx]

    metrics = {
        "update_fidelity_mae": 0.0,
        "preservation_fidelity_mae": 0.0,
        "max_single_weight_drift": 0.0,
    }
    return W_new, metrics


def noisy_baseline_update(
    W: torch.Tensor,
    changed_indices: list[tuple[int, int]],
    new_values: torch.Tensor,
    sigma: float = NOISE_SIGMA,
) -> tuple[torch.Tensor, dict]:
    """Noisy baseline: direct assignment + Gaussian noise on unchanged weights.

    Returns:
        W_new: Updated weight matrix with noise on unchanged weights.
        metrics: Same format as crystal update metrics.
    """
    W_new = W.clone()

    # Apply the targeted updates
    for idx, (r, c) in enumerate(changed_indices):
        W_new[r, c] = new_values[idx]

    # Build unchanged mask
    rows, cols = W.shape
    unchanged_mask = torch.ones(rows, cols, dtype=torch.bool)
    for r, c in changed_indices:
        unchanged_mask[r, c] = False

    # Add noise to unchanged weights
    noise = torch.randn_like(W_new) * sigma
    W_new[unchanged_mask] += noise[unchanged_mask]

    # Clip to [-1, 1]
    W_new.clamp_(-1.0, 1.0)

    # Compute metrics
    with torch.no_grad():
        drift = (W_new[unchanged_mask] - W[unchanged_mask]).abs()
        preservation_mae = drift.mean().item()
        max_drift = drift.max().item()

    metrics = {
        "update_fidelity_mae": 0.0,
        "preservation_fidelity_mae": preservation_mae,
        "max_single_weight_drift": max_drift,
    }
    return W_new, metrics
