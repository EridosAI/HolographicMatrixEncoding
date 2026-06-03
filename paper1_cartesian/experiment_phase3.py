"""
Phase 3: Optimise Dual-Matrix Encoding — Experiment Runner

Reproduces the Phase 2 dual-matrix interleaved update protocol with
configurable parameters. Prints greppable metrics block at the end.
Includes canary checks.
"""

import torch
import math
import time
import sys
import os

from config import (
    DEVICE, DTYPE_REAL, SEED,
    NX, NY, N0, WAVELENGTH, VOXEL_SIZE,
    WEIGHT_ROWS, WEIGHT_COLS,
    RESULTS_DIR,
)
from bpm import make_input_field, bpm_forward, readout_weights

# ── Phase 3 Configuration (baseline = Phase 2 defaults) ─────────────────────

P3_NZ = 128
P3_DN_MAX = 0.05

P3_THETA1 = 0.0
P3_THETA2_DEG = 5.0
P3_THETA2 = math.radians(P3_THETA2_DEG)

P3_ENCODE_LR = 1e-3
P3_ENCODE_MAX_ITER = 5000
P3_ENCODE_PATIENCE = 200
P3_ENCODE_CONVERGENCE_MAE = 0.01

P3_UPDATE_LR = 5e-4
P3_UPDATE_MAX_ITER = 3000
P3_UPDATE_PATIENCE = 150
P3_UPDATE_CONVERGENCE_MAE = 0.02
P3_UPDATE_ALPHA = 1.0
P3_UPDATE_BETA = 1.0

P3_NUM_ROUNDS = 125
P3_WEIGHTS_PER_UPDATE = 1

P3_RESULTS_DIR = os.path.join(RESULTS_DIR, "phase3")

# ── Canary thresholds ────────────────────────────────────────────────────────

CANARY_W1_CUM_MAE_MAX = 0.05
CANARY_PEAK_VRAM_MB = 14000
CANARY_TOTAL_TIME_S = 3 * 3600
CANARY_W2_CUM_MAE_MAX = 1.0
CANARY_DRIFT_SLOPE_WINDOW = 10
CANARY_DRIFT_SLOPE_FACTOR = 5.0


# ── Helpers ──────────────────────────────────────────────────────────────────

def create_volume_p3(nx=NX, ny=NY, nz=P3_NZ, device=DEVICE):
    V = torch.full((nx, ny, nz), N0, dtype=DTYPE_REAL, device=device,
                   requires_grad=True)
    return V


def create_readout_params(device=DEVICE):
    bias = torch.tensor(1.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
    scale = torch.tensor(5.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
    return bias, scale


def forward_at_angle(volume, angle):
    E_in = make_input_field(volume.shape[0], volume.shape[1],
                            angle=angle, device=volume.device)
    return bpm_forward(volume, E_in)


def readout_at_angle(volume, angle, bias, scale):
    E_out = forward_at_angle(volume, angle)
    return readout_weights(E_out, bias, scale,
                           rows=WEIGHT_ROWS, cols=WEIGHT_COLS)


def generate_experiment_data(seed):
    torch.manual_seed(seed)
    W1_init = torch.rand(WEIGHT_ROWS, WEIGHT_COLS) * 2 - 1
    W2_init = torch.rand(WEIGHT_ROWS, WEIGHT_COLS) * 2 - 1

    all_positions = [(r, c) for r in range(WEIGHT_ROWS) for c in range(WEIGHT_COLS)]
    k = P3_WEIGHTS_PER_UPDATE

    torch.manual_seed(seed + 1000)
    rounds_data = []
    for _ in range(P3_NUM_ROUNDS):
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


# ── Encoding ─────────────────────────────────────────────────────────────────

def encode_single_angle(volume, W_target, angle, bias, scale,
                         lr=P3_ENCODE_LR, max_iter=P3_ENCODE_MAX_ITER,
                         patience=P3_ENCODE_PATIENCE,
                         convergence_mae=P3_ENCODE_CONVERGENCE_MAE,
                         verbose=True, label=""):
    if not volume.requires_grad:
        volume = volume.detach().requires_grad_(True)

    W_target = W_target.to(DEVICE)

    optimiser = torch.optim.Adam([
        {"params": [volume], "lr": lr},
        {"params": [bias, scale], "lr": lr * 10},
    ])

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
            volume.clamp_(N0 - P3_DN_MAX, N0 + P3_DN_MAX)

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

        if verbose and (step % 500 == 0 or step == max_iter - 1):
            print(f"  {label} step {step:5d} | MAE: {mae:.4f}")

        if mae < convergence_mae:
            if verbose:
                print(f"  {label} converged at step {step} with MAE {mae:.4f}")
            break
        if steps_no_improve >= patience:
            if verbose:
                print(f"  {label} early stop at step {step} (best MAE {best_mae:.4f})")
            break

    if best_state is not None:
        volume, bias, scale = best_state

    volume = volume.detach().requires_grad_(True)
    bias = bias.detach().requires_grad_(False)
    scale = scale.detach().requires_grad_(False)
    return volume, bias, scale


def encode_second_angle_joint(volume, W1_target, angle1, bias1, scale1,
                               W2_target, angle2, bias2, scale2,
                               lr=P3_ENCODE_LR, max_iter=P3_ENCODE_MAX_ITER,
                               patience=P3_ENCODE_PATIENCE,
                               convergence_mae=P3_ENCODE_CONVERGENCE_MAE,
                               verbose=True):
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

    best_joint_mae = float("inf")
    best_state = None
    steps_no_improve = 0

    for step in range(max_iter):
        optimiser.zero_grad()

        W2_rec = readout_at_angle(volume, angle2, bias2, scale2)
        loss_w2 = torch.nn.functional.mse_loss(W2_rec, W2_target)

        W1_rec = readout_at_angle(volume, angle1, bias1, scale1)
        loss_w1 = torch.nn.functional.mse_loss(W1_rec, W1_target)

        loss = loss_w2 + loss_w1
        loss.backward()
        optimiser.step()

        with torch.no_grad():
            volume.clamp_(N0 - P3_DN_MAX, N0 + P3_DN_MAX)

        with torch.no_grad():
            mae2 = (W2_rec - W2_target).abs().mean().item()
            mae1 = (W1_rec - W1_target).abs().mean().item()

        joint_mae = max(mae1, mae2)
        if joint_mae < best_joint_mae:
            best_joint_mae = joint_mae
            best_state = (volume.detach().clone(),
                          bias2.detach().clone(),
                          scale2.detach().clone())
            steps_no_improve = 0
        else:
            steps_no_improve += 1

        if verbose and (step % 500 == 0 or step == max_iter - 1):
            print(f"  Joint step {step:5d} | W2 MAE: {mae2:.4f} | W1 MAE: {mae1:.4f}")

        if mae2 < convergence_mae and mae1 < convergence_mae:
            if verbose:
                print(f"  Joint converged at step {step}")
            break
        if steps_no_improve >= patience:
            if verbose:
                print(f"  Joint early stop at step {step} (best joint MAE {best_joint_mae:.4f})")
            break

    if best_state is not None:
        volume, bias2, scale2 = best_state

    volume = volume.detach().requires_grad_(True)
    bias2 = bias2.detach().requires_grad_(False)
    scale2 = scale2.detach().requires_grad_(False)
    return volume, bias2, scale2


# ── Interleaved Update ───────────────────────────────────────────────────────

def dual_targeted_update(volume, angle_update, angle_preserve,
                          bias_update, scale_update,
                          bias_preserve, scale_preserve,
                          changed_indices, new_values,
                          W_intended_update, W_intended_preserve,
                          alpha=P3_UPDATE_ALPHA, beta=P3_UPDATE_BETA,
                          lr=P3_UPDATE_LR, max_iter=P3_UPDATE_MAX_ITER,
                          patience=P3_UPDATE_PATIENCE,
                          convergence_mae=P3_UPDATE_CONVERGENCE_MAE,
                          verbose=False):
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

        W_up_rec = readout_at_angle(V, angle_update, bias_update, scale_update)
        loss_changed = torch.nn.functional.mse_loss(
            W_up_rec[changed_mask], new_values)
        loss_unchanged = torch.nn.functional.mse_loss(
            W_up_rec[unchanged_mask], W_intended_update[unchanged_mask])

        W_pr_rec = readout_at_angle(V, angle_preserve, bias_preserve, scale_preserve)
        loss_preserve = torch.nn.functional.mse_loss(
            W_pr_rec, W_intended_preserve)

        loss = alpha * loss_changed + beta * loss_unchanged + beta * loss_preserve
        loss.backward()
        optimiser.step()

        with torch.no_grad():
            V.clamp_(N0 - P3_DN_MAX, N0 + P3_DN_MAX)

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

        if mae_changed < convergence_mae and steps_no_improve > 50:
            break
        if steps_no_improve >= patience:
            break

    # Check for NaN/Inf
    if torch.isnan(loss) or torch.isinf(loss):
        print("CANARY_FIRED: NaN/Inf in loss")
        sys.exit(1)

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


# ── Main Experiment ──────────────────────────────────────────────────────────

def run_phase3(seed=SEED, verbose=True):
    os.makedirs(P3_RESULTS_DIR, exist_ok=True)
    t_start = time.time()

    print("=" * 60)
    print("Phase 3: Optimise Dual-Matrix Encoding — Baseline Run")
    print(f"  Volume: {NX}x{NY}x{P3_NZ}")
    print(f"  Dn: +/-{P3_DN_MAX}")
    print(f"  theta1: {math.degrees(P3_THETA1):.1f} deg, theta2: {math.degrees(P3_THETA2):.1f} deg")
    print(f"  Seed: {seed}")
    print("=" * 60)

    W1_init, W2_init, rounds_data = generate_experiment_data(seed)

    # ── Dual encoding ────────────────────────────────────────────────────
    print("\nEncoding W1 at theta1...")
    volume = create_volume_p3()
    bias1, scale1 = create_readout_params()
    volume, bias1, scale1 = encode_single_angle(
        volume, W1_init.to(DEVICE), P3_THETA1, bias1, scale1,
        verbose=verbose, label="W1")

    t_encode_start = time.time()

    print("\nEncoding W2 at theta2 (joint, preserving W1)...")
    bias2, scale2 = create_readout_params()
    volume, bias2, scale2 = encode_second_angle_joint(
        volume, W1_init.to(DEVICE), P3_THETA1, bias1, scale1,
        W2_init.to(DEVICE), P3_THETA2, bias2, scale2,
        verbose=verbose)

    encoding_time = time.time() - t_encode_start

    with torch.no_grad():
        W1_read = readout_at_angle(volume, P3_THETA1, bias1, scale1)
        W2_read = readout_at_angle(volume, P3_THETA2, bias2, scale2)
        w1_enc_mae = (W1_read - W1_init.to(DEVICE)).abs().mean().item()
        w2_enc_mae = (W2_read - W2_init.to(DEVICE)).abs().mean().item()
    print(f"\nAfter dual encoding: W1 MAE={w1_enc_mae:.4f}, W2 MAE={w2_enc_mae:.4f}")

    # ── Interleaved updates ──────────────────────────────────────────────
    print(f"\nRunning {P3_NUM_ROUNDS} interleaved update rounds...")

    W1_intended = W1_init.clone().to(DEVICE)
    W2_intended = W2_init.clone().to(DEVICE)

    cum_mae_w1_history = []
    cum_mae_w2_history = []
    cross_drift_w1_on_w2_list = []
    cross_drift_w2_on_w1_list = []

    peak_vram_mb = 0.0

    for t in range(P3_NUM_ROUNDS):
        t0 = time.time()
        rd = rounds_data[t]

        # ── W1 update ────────────────────────────────────────────────
        with torch.no_grad():
            W2_before = readout_at_angle(volume, P3_THETA2, bias2, scale2).clone()

        volume, m1 = dual_targeted_update(
            volume, P3_THETA1, P3_THETA2,
            bias1, scale1, bias2, scale2,
            rd["w1_changed"], rd["w1_new_vals"], W1_intended, W2_intended)

        for idx, (r, c) in enumerate(rd["w1_changed"]):
            W1_intended[r, c] = rd["w1_new_vals"][idx]

        with torch.no_grad():
            W2_after = readout_at_angle(volume, P3_THETA2, bias2, scale2)
            w1_cross_drift = (W2_after - W2_before).abs().mean().item()

        # ── W2 update ────────────────────────────────────────────────
        with torch.no_grad():
            W1_before = readout_at_angle(volume, P3_THETA1, bias1, scale1).clone()

        volume, m2 = dual_targeted_update(
            volume, P3_THETA2, P3_THETA1,
            bias2, scale2, bias1, scale1,
            rd["w2_changed"], rd["w2_new_vals"], W2_intended, W1_intended)

        for idx, (r, c) in enumerate(rd["w2_changed"]):
            W2_intended[r, c] = rd["w2_new_vals"][idx]

        with torch.no_grad():
            W1_after = readout_at_angle(volume, P3_THETA1, bias1, scale1)
            w2_cross_drift = (W1_after - W1_before).abs().mean().item()

        # ── Cumulative MAE ───────────────────────────────────────────
        with torch.no_grad():
            W1_read = readout_at_angle(volume, P3_THETA1, bias1, scale1)
            W2_read = readout_at_angle(volume, P3_THETA2, bias2, scale2)
            cum_mae_w1 = (W1_read - W1_intended).abs().mean().item()
            cum_mae_w2 = (W2_read - W2_intended).abs().mean().item()

        cum_mae_w1_history.append(cum_mae_w1)
        cum_mae_w2_history.append(cum_mae_w2)
        cross_drift_w1_on_w2_list.append(w1_cross_drift)
        cross_drift_w2_on_w1_list.append(w2_cross_drift)

        # Track peak VRAM
        if torch.cuda.is_available():
            vram = torch.cuda.max_memory_allocated() / 1e6
            if vram > peak_vram_mb:
                peak_vram_mb = vram

        elapsed = time.time() - t0

        if verbose and (t % 5 == 0 or t == P3_NUM_ROUNDS - 1):
            print(f"  Round {t:3d} | W1 MAE: {cum_mae_w1:.4f} | W2 MAE: {cum_mae_w2:.4f} | "
                  f"x-drift: {w1_cross_drift:.4f}/{w2_cross_drift:.4f} | {elapsed:.1f}s")

        # ── Canary checks (per-round) ────────────────────────────────
        if cum_mae_w2 > CANARY_W2_CUM_MAE_MAX:
            print(f"CANARY_FIRED: w2_cum_mae={cum_mae_w2:.6f} > {CANARY_W2_CUM_MAE_MAX}")
            sys.exit(1)

        if t == 0 and cum_mae_w1 == 0.0:
            print("CANARY_FIRED: w1_cum_mae=0.0 after round 1 (likely bug)")
            sys.exit(1)

        # Drift slope check — only fire if both ratio and absolute level are high
        if len(cum_mae_w2_history) >= CANARY_DRIFT_SLOPE_WINDOW:
            window = cum_mae_w2_history[-CANARY_DRIFT_SLOPE_WINDOW:]
            if (window[-1] > CANARY_DRIFT_SLOPE_FACTOR * window[0]
                    and window[0] > 0.01
                    and window[-1] > 0.1):
                print(f"CANARY_FIRED: w2_cum_mae accelerating drift "
                      f"({window[0]:.4f} -> {window[-1]:.4f} over {CANARY_DRIFT_SLOPE_WINDOW} rounds)")
                sys.exit(1)

        # Time canary
        elapsed_total = time.time() - t_start
        if elapsed_total > CANARY_TOTAL_TIME_S:
            print(f"CANARY_FIRED: total_time={elapsed_total:.0f}s > {CANARY_TOTAL_TIME_S}s")
            sys.exit(1)

        # VRAM canary
        if peak_vram_mb > CANARY_PEAK_VRAM_MB:
            print(f"CANARY_FIRED: peak_vram={peak_vram_mb:.0f}MB > {CANARY_PEAK_VRAM_MB}MB")
            sys.exit(1)

    # ── Final canary checks ──────────────────────────────────────────────
    final_w1_cum_mae = cum_mae_w1_history[-1]
    final_w2_cum_mae = cum_mae_w2_history[-1]
    avg_cross_w1_on_w2 = sum(cross_drift_w1_on_w2_list) / len(cross_drift_w1_on_w2_list)
    avg_cross_w2_on_w1 = sum(cross_drift_w2_on_w1_list) / len(cross_drift_w2_on_w1_list)

    if final_w1_cum_mae > CANARY_W1_CUM_MAE_MAX:
        print(f"CANARY_FIRED: final w1_cum_mae={final_w1_cum_mae:.6f} > {CANARY_W1_CUM_MAE_MAX}")
        sys.exit(1)

    total_time = time.time() - t_start
    status = "OK"

    # ── Print greppable metrics block ────────────────────────────────────
    print("\n---")
    print(f"w2_cum_mae:               {final_w2_cum_mae:.6f}")
    print(f"w1_cum_mae:               {final_w1_cum_mae:.6f}")
    print(f"cross_drift_w1_on_w2:     {avg_cross_w1_on_w2:.6f}")
    print(f"cross_drift_w2_on_w1:     {avg_cross_w2_on_w1:.6f}")
    print(f"encoding_time_s:          {encoding_time:.1f}")
    print(f"total_time_s:             {total_time:.1f}")
    print(f"peak_vram_mb:             {peak_vram_mb:.1f}")
    print(f"num_rounds:               {P3_NUM_ROUNDS}")
    print(f"status:                   {status}")


if __name__ == "__main__":
    run_phase3()
