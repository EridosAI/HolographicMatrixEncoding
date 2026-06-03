"""
Phase 2: Angle Multiplexing — Two Matrices, Shared Volume

Tests whether two weight matrices, encoded at different reference beam angles
in the same voxel volume, can be independently updated while preserving both.
This is the continual learning experiment with structural protection via
angular Bragg selectivity.
"""

import torch
import json
import os
import math
import time
from config import (
    DEVICE, DTYPE_REAL, SEED,
    NX, NY, N0, WAVELENGTH, VOXEL_SIZE,
    WEIGHT_ROWS, WEIGHT_COLS,
    RESULTS_DIR,
)
from bpm import make_input_field, bpm_forward, readout_weights

# ── Phase 2 Configuration ─────────────────────────────────────────────────────
P2_NZ = 128              # 128³ volume (Phase 1 used NZ=64)
P2_DN_MAX = 0.05         # ±0.05 (known good from Phase 1 diagnostics)

P2_THETA1 = 0.0                        # θ₁ = 0° (radians)
P2_THETA2_DEG = 2.0                    # θ₂ = 2° (tuneable)
P2_THETA2 = math.radians(P2_THETA2_DEG)

P2_ENCODE_LR = 1e-3
P2_ENCODE_MAX_ITER = 5000
P2_ENCODE_PATIENCE = 200
P2_ENCODE_CONVERGENCE_MAE = 0.01

P2_UPDATE_LR = 5e-4
P2_UPDATE_MAX_ITER = 3000
P2_UPDATE_PATIENCE = 150
P2_UPDATE_CONVERGENCE_MAE = 0.02
P2_UPDATE_ALPHA = 1.0
P2_UPDATE_BETA = 1.0

P2_NUM_ROUNDS = 50
P2_WEIGHTS_PER_UPDATE = 5

P2_RESULTS_DIR = os.path.join(RESULTS_DIR, "phase2")


# ── Helpers ────────────────────────────────────────────────────────────────────

def create_volume_p2(device=DEVICE):
    """Create 128³ uniform refractive index volume at n₀."""
    V = torch.full((NX, NY, P2_NZ), N0, dtype=DTYPE_REAL, device=device,
                   requires_grad=True)
    return V


def create_readout_params(device=DEVICE):
    """Create learnable readout parameters (bias and scale)."""
    bias = torch.tensor(1.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
    scale = torch.tensor(5.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
    return bias, scale


def forward_at_angle(volume, angle):
    """BPM forward pass with a tilted plane-wave input at given angle."""
    E_in = make_input_field(volume.shape[0], volume.shape[1],
                            angle=angle, device=volume.device)
    return bpm_forward(volume, E_in)


def readout_at_angle(volume, angle, bias, scale):
    """Full readout: forward pass at angle → intensity → weight matrix."""
    E_out = forward_at_angle(volume, angle)
    return readout_weights(E_out, bias, scale,
                           rows=WEIGHT_ROWS, cols=WEIGHT_COLS)


def generate_experiment_data(seed):
    """Pre-generate all random data for reproducibility across experiments.

    Returns the same initial matrices and per-round update targets so that
    the main experiment, single-matrix baseline, and two-volume baseline
    all operate on identical random sequences.
    """
    torch.manual_seed(seed)
    W1_init = torch.rand(WEIGHT_ROWS, WEIGHT_COLS) * 2 - 1
    W2_init = torch.rand(WEIGHT_ROWS, WEIGHT_COLS) * 2 - 1

    all_positions = [(r, c) for r in range(WEIGHT_ROWS) for c in range(WEIGHT_COLS)]
    k = P2_WEIGHTS_PER_UPDATE

    torch.manual_seed(seed + 1000)
    rounds_data = []
    for _ in range(P2_NUM_ROUNDS):
        perm1 = torch.randperm(len(all_positions))[:k]
        changed1 = [all_positions[p] for p in perm1]
        new_vals1 = torch.rand(k) * 2 - 1

        perm2 = torch.randperm(len(all_positions))[:k]
        changed2 = [all_positions[p] for p in perm2]
        new_vals2 = torch.rand(k) * 2 - 1

        rounds_data.append({
            "w1_changed": changed1, "w1_new_vals": new_vals1,
            "w2_changed": changed2, "w2_new_vals": new_vals2,
        })

    return W1_init, W2_init, rounds_data


# ── Step 1: Verify Angle Separation ───────────────────────────────────────────

def verify_angle_separation():
    """Confirm that propagating at two different angles gives different outputs."""
    print("\nStep 1: Verifying angle separation...")
    V = create_volume_p2()
    with torch.no_grad():
        E1 = forward_at_angle(V, P2_THETA1)
        E2 = forward_at_angle(V, P2_THETA2)

        I1 = E1.real**2 + E1.imag**2
        I2 = E2.real**2 + E2.imag**2

        diff = (I1 - I2).abs().mean().item()
        corr = torch.corrcoef(torch.stack([I1.flatten(), I2.flatten()]))[0, 1].item()

    print(f"  θ₁={math.degrees(P2_THETA1):.1f}°, θ₂={math.degrees(P2_THETA2):.1f}°")
    print(f"  Mean intensity difference: {diff:.6f}")
    print(f"  Intensity correlation: {corr:.6f}")

    del V
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return diff, corr


# ── Step 2: Dual Matrix Encoding ──────────────────────────────────────────────

def encode_single_angle(volume, W_target, angle, bias, scale,
                         lr=P2_ENCODE_LR, max_iter=P2_ENCODE_MAX_ITER,
                         patience=P2_ENCODE_PATIENCE,
                         convergence_mae=P2_ENCODE_CONVERGENCE_MAE,
                         verbose=True, label=""):
    """Encode a single matrix at a given angle (standard encoding)."""
    if not volume.requires_grad:
        volume = volume.detach().requires_grad_(True)

    W_target = W_target.to(DEVICE)

    optimiser = torch.optim.Adam([
        {"params": [volume], "lr": lr},
        {"params": [bias, scale], "lr": lr * 10},
    ])

    loss_curve = []
    best_mae = float("inf")
    best_state = None
    steps_no_improve = 0

    for step in range(max_iter):
        optimiser.zero_grad()
        W_rec = readout_at_angle(volume, angle, bias, scale)
        loss = torch.nn.functional.mse_loss(W_rec, W_target)
        loss.backward()
        optimiser.step()

        with torch.no_grad():
            volume.clamp_(N0 - P2_DN_MAX, N0 + P2_DN_MAX)

        loss_val = loss.item()
        loss_curve.append(loss_val)

        with torch.no_grad():
            mae = (W_rec - W_target).abs().mean().item()

        if mae < best_mae:
            best_mae = mae
            best_state = (volume.detach().clone(),
                          bias.detach().clone(),
                          scale.detach().clone())
            steps_no_improve = 0
        else:
            steps_no_improve += 1

        if verbose and (step % 200 == 0 or step == max_iter - 1):
            print(f"  {label} step {step:5d} | MSE: {loss_val:.6f} | MAE: {mae:.4f} | "
                  f"bias: {bias.item():.4f} | scale: {scale.item():.4f}")

        if mae < convergence_mae:
            if verbose:
                print(f"  {label} converged at step {step} with MAE {mae:.4f}")
            break
        if steps_no_improve >= patience:
            if verbose:
                print(f"  {label} early stop at step {step} (best MAE {best_mae:.4f})")
            break

    # Restore best state
    if best_state is not None:
        volume, bias, scale = best_state

    volume = volume.detach().requires_grad_(True)
    bias = bias.detach().requires_grad_(False)
    scale = scale.detach().requires_grad_(False)
    return volume, bias, scale, loss_curve


def encode_second_angle_joint(volume, W1_target, angle1, bias1, scale1,
                               W2_target, angle2, bias2, scale2,
                               lr=P2_ENCODE_LR, max_iter=P2_ENCODE_MAX_ITER,
                               patience=P2_ENCODE_PATIENCE,
                               convergence_mae=P2_ENCODE_CONVERGENCE_MAE,
                               verbose=True):
    """Encode W₂ at angle₂ while preserving W₁ at angle₁ via joint loss.

    Loss = MSE(readout_at_θ₂, W₂_target) + MSE(readout_at_θ₁, W₁_target)

    Only volume and (bias2, scale2) are optimised. (bias1, scale1) are frozen.
    """
    if not volume.requires_grad:
        volume = volume.detach().requires_grad_(True)

    bias2 = bias2.detach().requires_grad_(True)
    scale2 = scale2.detach().requires_grad_(True)

    W1_target = W1_target.to(DEVICE)
    W2_target = W2_target.to(DEVICE)

    optimiser = torch.optim.Adam([
        {"params": [volume], "lr": lr},
        {"params": [bias2, scale2], "lr": lr * 10},
    ])

    loss_curve = {"total": [], "w2": [], "w1_preserve": []}
    best_joint_mae = float("inf")
    best_state = None
    steps_no_improve = 0

    for step in range(max_iter):
        optimiser.zero_grad()

        # Forward at θ₂ — learn W₂
        W2_rec = readout_at_angle(volume, angle2, bias2, scale2)
        loss_w2 = torch.nn.functional.mse_loss(W2_rec, W2_target)

        # Forward at θ₁ — preserve W₁ (bias1/scale1 frozen, no grad)
        W1_rec = readout_at_angle(volume, angle1, bias1, scale1)
        loss_w1 = torch.nn.functional.mse_loss(W1_rec, W1_target)

        loss = loss_w2 + loss_w1
        loss.backward()
        optimiser.step()

        with torch.no_grad():
            volume.clamp_(N0 - P2_DN_MAX, N0 + P2_DN_MAX)

        loss_curve["total"].append(loss.item())
        loss_curve["w2"].append(loss_w2.item())
        loss_curve["w1_preserve"].append(loss_w1.item())

        with torch.no_grad():
            mae2 = (W2_rec - W2_target).abs().mean().item()
            mae1 = (W1_rec - W1_target).abs().mean().item()

        # Track best state using joint metric (worst of the two MAEs)
        joint_mae = max(mae1, mae2)
        if joint_mae < best_joint_mae:
            best_joint_mae = joint_mae
            best_state = (volume.detach().clone(),
                          bias2.detach().clone(),
                          scale2.detach().clone())
            steps_no_improve = 0
        else:
            steps_no_improve += 1

        if verbose and (step % 200 == 0 or step == max_iter - 1):
            print(f"  Joint step {step:5d} | W₂ MAE: {mae2:.4f} | W₁ MAE: {mae1:.4f} | "
                  f"loss: {loss.item():.6f}")

        if mae2 < convergence_mae and mae1 < convergence_mae:
            if verbose:
                print(f"  Joint converged at step {step} "
                      f"(W₂ MAE {mae2:.4f}, W₁ MAE {mae1:.4f})")
            break
        if steps_no_improve >= patience:
            if verbose:
                print(f"  Joint early stop at step {step} "
                      f"(best joint MAE {best_joint_mae:.4f})")
            break

    # Restore best state
    if best_state is not None:
        volume, bias2, scale2 = best_state

    volume = volume.detach().requires_grad_(True)
    bias2 = bias2.detach().requires_grad_(False)
    scale2 = scale2.detach().requires_grad_(False)
    return volume, bias2, scale2, loss_curve


# ── Step 3: Interleaved Update ─────────────────────────────────────────────────

def dual_targeted_update(volume, angle_update, angle_preserve,
                          bias_update, scale_update,
                          bias_preserve, scale_preserve,
                          changed_indices, new_values,
                          W_intended_update, W_intended_preserve,
                          alpha=P2_UPDATE_ALPHA, beta=P2_UPDATE_BETA,
                          lr=P2_UPDATE_LR, max_iter=P2_UPDATE_MAX_ITER,
                          patience=P2_UPDATE_PATIENCE,
                          convergence_mae=P2_UPDATE_CONVERGENCE_MAE,
                          verbose=False):
    """Update weights in one matrix while preserving both matrices.

    Loss = α * MSE(W_update[changed], targets)
         + β * MSE(W_update[unchanged], W_intended_update[unchanged])
         + β * MSE(W_preserve[all], W_intended_preserve[all])

    Two BPM forward passes per optimisation step (one per angle).
    """
    V = volume.detach().clone().requires_grad_(True)
    new_values = new_values.to(DEVICE)
    W_intended_update = W_intended_update.to(DEVICE)
    W_intended_preserve = W_intended_preserve.to(DEVICE)

    rows, cols = W_intended_update.shape

    changed_mask = torch.zeros(rows, cols, dtype=torch.bool, device=DEVICE)
    for r, c in changed_indices:
        changed_mask[r, c] = True
    unchanged_mask = ~changed_mask

    optimiser = torch.optim.Adam([V], lr=lr)
    best_total_mae = float("inf")
    steps_no_improve = 0

    for step in range(max_iter):
        optimiser.zero_grad()

        # Forward at update angle
        W_up_rec = readout_at_angle(V, angle_update, bias_update, scale_update)
        loss_changed = torch.nn.functional.mse_loss(
            W_up_rec[changed_mask], new_values)
        loss_unchanged = torch.nn.functional.mse_loss(
            W_up_rec[unchanged_mask], W_intended_update[unchanged_mask])

        # Forward at preserve angle
        W_pr_rec = readout_at_angle(V, angle_preserve, bias_preserve, scale_preserve)
        loss_preserve = torch.nn.functional.mse_loss(
            W_pr_rec, W_intended_preserve)

        loss = alpha * loss_changed + beta * loss_unchanged + beta * loss_preserve
        loss.backward()
        optimiser.step()

        with torch.no_grad():
            V.clamp_(N0 - P2_DN_MAX, N0 + P2_DN_MAX)

        with torch.no_grad():
            mae_changed = (W_up_rec[changed_mask] - new_values).abs().mean().item()
            mae_unchanged = (W_up_rec[unchanged_mask] -
                             W_intended_update[unchanged_mask]).abs().mean().item()
            total_mae = mae_changed + mae_unchanged

        if total_mae < best_total_mae:
            best_total_mae = total_mae
            steps_no_improve = 0
        else:
            steps_no_improve += 1

        if verbose and (step % 200 == 0):
            print(f"    Step {step:5d} | changed: {mae_changed:.4f} | "
                  f"unchanged: {mae_unchanged:.4f} | preserve: {loss_preserve.item():.6f}")

        if mae_changed < convergence_mae and steps_no_improve > 50:
            break
        if steps_no_improve >= patience:
            break

    # Final readout
    with torch.no_grad():
        W_up_final = readout_at_angle(V, angle_update, bias_update, scale_update)
        update_fidelity = (W_up_final[changed_mask] - new_values).abs().mean().item()
        preservation_mae = (W_up_final[unchanged_mask] -
                            W_intended_update[unchanged_mask]).abs().mean().item()

    metrics = {
        "update_fidelity_mae": update_fidelity,
        "preservation_fidelity_mae": preservation_mae,
        "steps": step + 1,
    }

    V = V.detach().requires_grad_(True)
    return V, metrics


def single_angle_update(volume, angle, bias, scale,
                         changed_indices, new_values, W_intended,
                         alpha=P2_UPDATE_ALPHA, beta=P2_UPDATE_BETA,
                         lr=P2_UPDATE_LR, max_iter=P2_UPDATE_MAX_ITER,
                         patience=P2_UPDATE_PATIENCE,
                         convergence_mae=P2_UPDATE_CONVERGENCE_MAE):
    """Single-angle targeted update (for baselines). One forward pass per step."""
    V = volume.detach().clone().requires_grad_(True)
    new_values = new_values.to(DEVICE)
    W_intended = W_intended.to(DEVICE)

    rows, cols = W_intended.shape
    changed_mask = torch.zeros(rows, cols, dtype=torch.bool, device=DEVICE)
    for r, c in changed_indices:
        changed_mask[r, c] = True
    unchanged_mask = ~changed_mask

    optimiser = torch.optim.Adam([V], lr=lr)
    best_total_mae = float("inf")
    steps_no_improve = 0

    for step in range(max_iter):
        optimiser.zero_grad()
        W_rec = readout_at_angle(V, angle, bias, scale)
        loss = (alpha * torch.nn.functional.mse_loss(W_rec[changed_mask], new_values) +
                beta * torch.nn.functional.mse_loss(W_rec[unchanged_mask],
                                                     W_intended[unchanged_mask]))
        loss.backward()
        optimiser.step()

        with torch.no_grad():
            V.clamp_(N0 - P2_DN_MAX, N0 + P2_DN_MAX)
            mae_c = (W_rec[changed_mask] - new_values).abs().mean().item()
            mae_u = (W_rec[unchanged_mask] - W_intended[unchanged_mask]).abs().mean().item()
            total = mae_c + mae_u

        if total < best_total_mae:
            best_total_mae = total
            steps_no_improve = 0
        else:
            steps_no_improve += 1

        if mae_c < convergence_mae and steps_no_improve > 50:
            break
        if steps_no_improve >= patience:
            break

    V = V.detach().requires_grad_(True)
    return V


def run_interleaved_updates(volume, bias1, scale1, bias2, scale2,
                             W1_intended, W2_intended, rounds_data,
                             verbose=True):
    """Run 50 rounds of interleaved updates on both matrices."""
    update_log = []

    for t in range(P2_NUM_ROUNDS):
        t0 = time.time()
        rd = rounds_data[t]
        changed1 = rd["w1_changed"]
        new_vals1 = rd["w1_new_vals"].to(DEVICE)
        changed2 = rd["w2_changed"]
        new_vals2 = rd["w2_new_vals"].to(DEVICE)

        # ── W₁ update ─────────────────────────────────────────────────────
        # Read W₂ BEFORE W₁ update (cross-drift measurement)
        with torch.no_grad():
            W2_before = readout_at_angle(volume, P2_THETA2, bias2, scale2).clone()

        volume, m1 = dual_targeted_update(
            volume, P2_THETA1, P2_THETA2,
            bias1, scale1, bias2, scale2,
            changed1, new_vals1, W1_intended, W2_intended,
        )

        # Update W₁ intended
        for idx, (r, c) in enumerate(changed1):
            W1_intended[r, c] = new_vals1[idx]

        # Read W₂ AFTER W₁ update (cross-drift)
        with torch.no_grad():
            W2_after = readout_at_angle(volume, P2_THETA2, bias2, scale2)
            w1_cross_drift = (W2_after - W2_before).abs().mean().item()

        # ── W₂ update ─────────────────────────────────────────────────────
        # Read W₁ BEFORE W₂ update
        with torch.no_grad():
            W1_before = readout_at_angle(volume, P2_THETA1, bias1, scale1).clone()

        volume, m2 = dual_targeted_update(
            volume, P2_THETA2, P2_THETA1,
            bias2, scale2, bias1, scale1,
            changed2, new_vals2, W2_intended, W1_intended,
        )

        # Update W₂ intended
        for idx, (r, c) in enumerate(changed2):
            W2_intended[r, c] = new_vals2[idx]

        # Read W₁ AFTER W₂ update (cross-drift)
        with torch.no_grad():
            W1_after = readout_at_angle(volume, P2_THETA1, bias1, scale1)
            w2_cross_drift = (W1_after - W1_before).abs().mean().item()

        # ── Cumulative MAE ─────────────────────────────────────────────────
        with torch.no_grad():
            W1_read = readout_at_angle(volume, P2_THETA1, bias1, scale1)
            W2_read = readout_at_angle(volume, P2_THETA2, bias2, scale2)
            cum_mae_w1 = (W1_read - W1_intended).abs().mean().item()
            cum_mae_w2 = (W2_read - W2_intended).abs().mean().item()

        elapsed = time.time() - t0

        round_log = {
            "round": t,
            "w1": {
                "changed_indices": changed1,
                "update_fidelity_mae": m1["update_fidelity_mae"],
                "preservation_fidelity_mae": m1["preservation_fidelity_mae"],
                "cumulative_mae": cum_mae_w1,
            },
            "w2": {
                "changed_indices": changed2,
                "update_fidelity_mae": m2["update_fidelity_mae"],
                "preservation_fidelity_mae": m2["preservation_fidelity_mae"],
                "cumulative_mae": cum_mae_w2,
            },
            "cross_drift": {
                "w2_drift_during_w1_update": w1_cross_drift,
                "w1_drift_during_w2_update": w2_cross_drift,
            },
            "elapsed_seconds": elapsed,
        }
        update_log.append(round_log)

        if verbose and (t % 5 == 0 or t == P2_NUM_ROUNDS - 1):
            print(f"  Round {t:3d} | W₁ MAE: {cum_mae_w1:.4f} | W₂ MAE: {cum_mae_w2:.4f} | "
                  f"x-drift: {w1_cross_drift:.4f}/{w2_cross_drift:.4f} | {elapsed:.1f}s")

    return volume, update_log


# ── Step 4: Baselines ──────────────────────────────────────────────────────────

def run_single_matrix_baseline(W1_init, rounds_data, verbose=True):
    """Baseline 1: Single matrix in 128³ volume, same update rate.

    Uses the same W₁ initial values and W₁ update sequence as the main
    experiment. Only one matrix, no cross-matrix concern.
    """
    print("\n" + "=" * 60)
    print("Baseline: Single matrix (128³ volume)")
    print("=" * 60)

    volume = create_volume_p2()
    bias, scale = create_readout_params()

    volume, bias, scale, _ = encode_single_angle(
        volume, W1_init.to(DEVICE), P2_THETA1, bias, scale,
        verbose=verbose, label="Single encode")

    W_intended = W1_init.clone().to(DEVICE)
    log = []

    for t in range(P2_NUM_ROUNDS):
        t0 = time.time()
        rd = rounds_data[t]
        changed = rd["w1_changed"]
        new_vals = rd["w1_new_vals"].to(DEVICE)

        volume = single_angle_update(
            volume, P2_THETA1, bias, scale,
            changed, new_vals, W_intended)

        for idx, (r, c) in enumerate(changed):
            W_intended[r, c] = new_vals[idx]

        with torch.no_grad():
            W_read = readout_at_angle(volume, P2_THETA1, bias, scale)
            cum_mae = (W_read - W_intended).abs().mean().item()

        elapsed = time.time() - t0
        log.append({"round": t, "cumulative_mae": cum_mae, "elapsed_seconds": elapsed})

        if verbose and (t % 10 == 0 or t == P2_NUM_ROUNDS - 1):
            print(f"  Round {t:3d} | MAE: {cum_mae:.4f} | {elapsed:.1f}s")

    return log


def run_two_volume_baseline(W1_init, W2_init, rounds_data, verbose=True):
    """Baseline 2: Two independent 128³ volumes (perfect isolation, 2x params).

    Each matrix is encoded and updated in its own volume. This is the ceiling
    for what's achievable — no cross-talk by construction.
    """
    print("\n" + "=" * 60)
    print("Baseline: Two independent volumes")
    print("=" * 60)

    # Encode each matrix in a separate volume
    V1 = create_volume_p2()
    b1, s1 = create_readout_params()
    V1, b1, s1, _ = encode_single_angle(
        V1, W1_init.to(DEVICE), P2_THETA1, b1, s1,
        verbose=verbose, label="V₁ encode")

    V2 = create_volume_p2()
    b2, s2 = create_readout_params()
    V2, b2, s2, _ = encode_single_angle(
        V2, W2_init.to(DEVICE), P2_THETA1, b2, s2,
        verbose=verbose, label="V₂ encode")

    W1_intended = W1_init.clone().to(DEVICE)
    W2_intended = W2_init.clone().to(DEVICE)

    log = []
    for t in range(P2_NUM_ROUNDS):
        t0 = time.time()
        rd = rounds_data[t]

        # W₁ update in V₁
        V1 = single_angle_update(
            V1, P2_THETA1, b1, s1,
            rd["w1_changed"], rd["w1_new_vals"].to(DEVICE), W1_intended)
        for idx, (r, c) in enumerate(rd["w1_changed"]):
            W1_intended[r, c] = rd["w1_new_vals"][idx]

        # W₂ update in V₂
        V2 = single_angle_update(
            V2, P2_THETA1, b2, s2,
            rd["w2_changed"], rd["w2_new_vals"].to(DEVICE), W2_intended)
        for idx, (r, c) in enumerate(rd["w2_changed"]):
            W2_intended[r, c] = rd["w2_new_vals"][idx]

        with torch.no_grad():
            cum1 = (readout_at_angle(V1, P2_THETA1, b1, s1) -
                    W1_intended).abs().mean().item()
            cum2 = (readout_at_angle(V2, P2_THETA1, b2, s2) -
                    W2_intended).abs().mean().item()

        elapsed = time.time() - t0
        log.append({
            "round": t,
            "w1_cumulative_mae": cum1,
            "w2_cumulative_mae": cum2,
            "elapsed_seconds": elapsed,
        })

        if verbose and (t % 10 == 0 or t == P2_NUM_ROUNDS - 1):
            print(f"  Round {t:3d} | W₁ MAE: {cum1:.4f} | W₂ MAE: {cum2:.4f} | {elapsed:.1f}s")

    return log


# ── Main Orchestrator ──────────────────────────────────────────────────────────

def run_phase2(seed=SEED, verbose=True):
    """Run the complete Phase 2 experiment."""
    os.makedirs(P2_RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("Phase 2: Angle Multiplexing — Two Matrices, Shared Volume")
    print(f"  Volume: {NX}×{NY}×{P2_NZ}")
    print(f"  Δn: ±{P2_DN_MAX}")
    print(f"  θ₁: {math.degrees(P2_THETA1):.1f}°, θ₂: {math.degrees(P2_THETA2):.1f}°")
    print(f"  Seed: {seed}")
    print("=" * 60)

    # Pre-generate all random data
    W1_init, W2_init, rounds_data = generate_experiment_data(seed)

    # ── Step 1: Verify angle separation ────────────────────────────────────
    verify_angle_separation()

    # ── Step 2: Dual matrix encoding ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 2: Dual matrix encoding")
    print("=" * 60)

    print("\n  Encoding W₁ at θ₁...")
    volume = create_volume_p2()
    bias1, scale1 = create_readout_params()
    volume, bias1, scale1, loss1 = encode_single_angle(
        volume, W1_init.to(DEVICE), P2_THETA1, bias1, scale1,
        verbose=verbose, label="W₁")

    with torch.no_grad():
        W1_read = readout_at_angle(volume, P2_THETA1, bias1, scale1)
        w1_enc_mae = (W1_read - W1_init.to(DEVICE)).abs().mean().item()
    print(f"  W₁ encoding MAE: {w1_enc_mae:.4f}")

    print("\n  Encoding W₂ at θ₂ (joint loss preserving W₁)...")
    bias2, scale2 = create_readout_params()
    volume, bias2, scale2, loss2 = encode_second_angle_joint(
        volume, W1_init.to(DEVICE), P2_THETA1, bias1, scale1,
        W2_init.to(DEVICE), P2_THETA2, bias2, scale2,
        verbose=verbose)

    with torch.no_grad():
        W1_read = readout_at_angle(volume, P2_THETA1, bias1, scale1)
        W2_read = readout_at_angle(volume, P2_THETA2, bias2, scale2)
        w1_final_mae = (W1_read - W1_init.to(DEVICE)).abs().mean().item()
        w2_final_mae = (W2_read - W2_init.to(DEVICE)).abs().mean().item()

    print(f"\n  After dual encoding:")
    print(f"    W₁ MAE: {w1_final_mae:.4f}")
    print(f"    W₂ MAE: {w2_final_mae:.4f}")

    encoding_data = {
        "w1_loss_curve": loss1,
        "w2_joint_loss_curves": loss2,
        "w1_encoding_mae": w1_enc_mae,
        "w1_final_mae": w1_final_mae,
        "w2_final_mae": w2_final_mae,
        "theta1_deg": math.degrees(P2_THETA1),
        "theta2_deg": math.degrees(P2_THETA2),
    }
    with open(os.path.join(P2_RESULTS_DIR, "phase2_dual_encoding.json"), "w") as f:
        json.dump(encoding_data, f, indent=2)

    # ── Step 3: Interleaved updates ────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"Step 3: Interleaved updates ({P2_NUM_ROUNDS} rounds)")
    print("=" * 60)

    W1_intended = W1_init.clone().to(DEVICE)
    W2_intended = W2_init.clone().to(DEVICE)

    volume, update_log = run_interleaved_updates(
        volume, bias1, scale1, bias2, scale2,
        W1_intended, W2_intended, rounds_data,
        verbose=verbose)

    with open(os.path.join(P2_RESULTS_DIR, "phase2_update_log.json"), "w") as f:
        json.dump(update_log, f, indent=2)

    cross_drift = [{
        "round": e["round"],
        "w2_drift_during_w1_update": e["cross_drift"]["w2_drift_during_w1_update"],
        "w1_drift_during_w2_update": e["cross_drift"]["w1_drift_during_w2_update"],
    } for e in update_log]
    with open(os.path.join(P2_RESULTS_DIR, "phase2_cross_drift.json"), "w") as f:
        json.dump(cross_drift, f, indent=2)

    # ── Step 4: Baselines ──────────────────────────────────────────────────
    single_log = run_single_matrix_baseline(W1_init, rounds_data, verbose=verbose)
    two_vol_log = run_two_volume_baseline(W1_init, W2_init, rounds_data, verbose=verbose)

    with open(os.path.join(P2_RESULTS_DIR, "phase2_baseline_single.json"), "w") as f:
        json.dump(single_log, f, indent=2)
    with open(os.path.join(P2_RESULTS_DIR, "phase2_baseline_two_volumes.json"), "w") as f:
        json.dump(two_vol_log, f, indent=2)

    # Save final state
    torch.save({
        "volume": volume.detach().cpu(),
        "bias1": bias1.cpu(), "scale1": scale1.cpu(),
        "bias2": bias2.cpu(), "scale2": scale2.cpu(),
    }, os.path.join(P2_RESULTS_DIR, "phase2_final_volume.pt"))

    print("\n" + "=" * 60)
    print("Phase 2 complete. Results saved to", P2_RESULTS_DIR)
    print("=" * 60)

    return update_log, single_log, two_vol_log, encoding_data


if __name__ == "__main__":
    update_log, single_log, two_vol_log, encoding_data = run_phase2()

    from phase2_plotting import (
        plot_phase2_fidelity, plot_phase2_cross_drift, plot_phase2_encoding)
    plot_phase2_fidelity(update_log, single_log, two_vol_log)
    plot_phase2_cross_drift(update_log)
    plot_phase2_encoding(encoding_data)
