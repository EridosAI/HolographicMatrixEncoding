"""
Initial matrix encoding (Component 3).

Given a target weight matrix W[rows, cols], optimise the voxel volume V
so that BPM readout recovers W.
"""

import torch
import json
import os
from config import (
    DEVICE, DTYPE_REAL,
    NX, NY, NZ, N0, DN_MAX,
    ENCODE_LR, ENCODE_MAX_ITER, ENCODE_CONVERGENCE_MAE, ENCODE_PATIENCE,
    RESULTS_DIR,
)
from bpm import bpm_forward, readout_weights


def create_volume(nx: int = NX, ny: int = NY, nz: int = NZ,
                  device=DEVICE) -> torch.Tensor:
    """Create a uniform refractive index volume at n₀."""
    V = torch.full((nx, ny, nz), N0, dtype=DTYPE_REAL, device=device,
                   requires_grad=True)
    return V


def create_readout_params(device=DEVICE) -> tuple[torch.Tensor, torch.Tensor]:
    """Create learnable readout parameters (bias and scale).

    bias: reference intensity (initialised to 1.0, the expected mean for unit input)
    scale: intensity-to-weight mapping scale (initialised so typical variations span [-1,1])
    """
    readout_bias = torch.tensor(1.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
    readout_scale = torch.tensor(5.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
    return readout_bias, readout_scale


def encode_matrix(W_target: torch.Tensor, volume: torch.Tensor | None = None,
                  readout_params: tuple[torch.Tensor, torch.Tensor] | None = None,
                  lr: float = ENCODE_LR, max_iter: int = ENCODE_MAX_ITER,
                  convergence_mae: float = ENCODE_CONVERGENCE_MAE,
                  patience: int = ENCODE_PATIENCE,
                  verbose: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[float]]:
    """Encode a target weight matrix into a voxel volume via gradient descent.

    Jointly optimises voxel values and readout affine parameters (bias, scale).

    Args:
        W_target: Target weight matrix [rows, cols], values in [-1, 1].
        volume: Starting volume. If None, creates uniform n₀ volume.
        readout_params: (bias, scale) tensors. If None, creates defaults.
        lr: Learning rate for Adam.
        max_iter: Maximum optimisation iterations.
        convergence_mae: Stop when per-weight MAE drops below this.
        patience: Stop if no improvement for this many steps.
        verbose: Print progress.

    Returns:
        volume: Optimised voxel volume (detached, clipped).
        readout_bias: Learned readout bias (detached).
        readout_scale: Learned readout scale (detached).
        loss_curve: List of MSE loss values per iteration.
    """
    if volume is None:
        volume = create_volume()

    if not volume.requires_grad:
        volume = volume.detach().requires_grad_(True)

    if readout_params is None:
        readout_bias, readout_scale = create_readout_params()
    else:
        readout_bias, readout_scale = readout_params

    W_target = W_target.to(DEVICE)

    # Optimise volume and readout params jointly
    optimiser = torch.optim.Adam([
        {"params": [volume], "lr": lr},
        {"params": [readout_bias, readout_scale], "lr": lr * 10},  # readout params learn faster
    ])

    loss_curve = []
    best_mae = float("inf")
    steps_without_improvement = 0

    for step in range(max_iter):
        optimiser.zero_grad()

        E_out = bpm_forward(volume)
        W_recovered = readout_weights(E_out, readout_bias, readout_scale,
                                      rows=W_target.shape[0], cols=W_target.shape[1])

        loss = torch.nn.functional.mse_loss(W_recovered, W_target)
        loss.backward()
        optimiser.step()

        # Clip to refractive index bounds
        with torch.no_grad():
            volume.clamp_(N0 - DN_MAX, N0 + DN_MAX)

        loss_val = loss.item()
        loss_curve.append(loss_val)

        with torch.no_grad():
            mae = (W_recovered - W_target).abs().mean().item()

        if mae < best_mae:
            best_mae = mae
            steps_without_improvement = 0
        else:
            steps_without_improvement += 1

        if verbose and (step % 100 == 0 or step == max_iter - 1):
            print(f"  Encode step {step:5d} | MSE: {loss_val:.6f} | MAE: {mae:.4f} | "
                  f"bias: {readout_bias.item():.4f} | scale: {readout_scale.item():.4f}")

        if mae < convergence_mae:
            if verbose:
                print(f"  Converged at step {step} with MAE {mae:.4f}")
            break

        if steps_without_improvement >= patience:
            if verbose:
                print(f"  Early stopping at step {step} (no improvement for {patience} steps, best MAE {best_mae:.4f})")
            break

    volume = volume.detach().requires_grad_(True)
    readout_bias = readout_bias.detach().requires_grad_(False)
    readout_scale = readout_scale.detach().requires_grad_(False)
    return volume, readout_bias, readout_scale, loss_curve


def save_encoding_convergence(loss_curve: list[float], path: str | None = None):
    """Save the encoding convergence curve to JSON."""
    if path is None:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, "initial_encoding_convergence.json")
    with open(path, "w") as f:
        json.dump({"loss_curve": loss_curve}, f, indent=2)
    print(f"  Saved encoding convergence to {path}")
