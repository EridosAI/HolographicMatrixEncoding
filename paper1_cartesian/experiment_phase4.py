"""
Phase 4: Scaling Experiments — Generalised N-matrix holographic continual learning.

Supports variable number of matrices, matrix sizes, volume sizes, and solver iterations.
Symmetric angle allocation: for N matrices at spacing S, angles are
  -(N-1)/2 * S, -(N-3)/2 * S, ..., +(N-1)/2 * S
"""

import torch
import math
import time
import sys
import os
import argparse
import json

from config import (
    DEVICE, DTYPE_REAL, SEED,
    NX, NY, N0, WAVELENGTH, VOXEL_SIZE,
    RESULTS_DIR,
)
from bpm import make_input_field, bpm_forward, readout_weights

# ── Defaults (Phase 3 best) ─────────────────────────────────────────────────
DEFAULT_NZ = 128
DEFAULT_DN_MAX = 0.05
DEFAULT_SPACING_DEG = 5.0
DEFAULT_N_MATRICES = 2
DEFAULT_MATRIX_ROWS = 16
DEFAULT_MATRIX_COLS = 16
DEFAULT_NUM_ROUNDS = 50
DEFAULT_WEIGHTS_PER_UPDATE = 5

# Encoding
DEFAULT_ENCODE_LR = 1e-3
DEFAULT_ENCODE_MAX_ITER = 5000
DEFAULT_ENCODE_PATIENCE = 200
DEFAULT_ENCODE_CONVERGENCE_MAE = 0.01

# Update solver
DEFAULT_UPDATE_LR = 5e-4
DEFAULT_UPDATE_MAX_ITER = 3000
DEFAULT_UPDATE_PATIENCE = 150
DEFAULT_UPDATE_CONVERGENCE_MAE = 0.02
DEFAULT_UPDATE_ALPHA = 1.0
DEFAULT_UPDATE_BETA = 1.0

# Canary thresholds
CANARY_MAE_MAX = 1.0
CANARY_PEAK_VRAM_MB = 70000       # 70 GB (H100 has 80 GB)
CANARY_TOTAL_TIME_S = 24 * 3600   # 24 hours (long runs in 4D)
CANARY_PER_ROUND_TIME_S = 600     # 10 min per round (for 4D long runs)


def parse_args():
    p = argparse.ArgumentParser(description="Phase 4 scaling experiments")
    p.add_argument("--n-matrices", type=int, default=DEFAULT_N_MATRICES)
    p.add_argument("--matrix-rows", type=int, default=DEFAULT_MATRIX_ROWS)
    p.add_argument("--matrix-cols", type=int, default=DEFAULT_MATRIX_COLS)
    p.add_argument("--volume-nx", type=int, default=NX)
    p.add_argument("--volume-ny", type=int, default=NY)
    p.add_argument("--volume-nz", type=int, default=DEFAULT_NZ)
    p.add_argument("--spacing-deg", type=float, default=DEFAULT_SPACING_DEG)
    p.add_argument("--update-max-iter", type=int, default=DEFAULT_UPDATE_MAX_ITER)
    p.add_argument("--num-rounds", type=int, default=DEFAULT_NUM_ROUNDS)
    p.add_argument("--weights-per-update", type=int, default=DEFAULT_WEIGHTS_PER_UPDATE)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--dn-max", type=float, default=DEFAULT_DN_MAX)
    p.add_argument("--exp-id", type=str, default="test")
    p.add_argument("--checkpoint-interval", type=int, default=0,
                    help="Save checkpoint every N rounds (0=disabled)")
    p.add_argument("--long-run-canary", action="store_true",
                    help="Use per-round time canary instead of total time canary")
    p.add_argument("--verbose", action="store_true", default=True)
    return p.parse_args()


def compute_angles(n_matrices, spacing_deg):
    """Symmetric angle allocation around 0."""
    spacing_rad = math.radians(spacing_deg)
    angles = []
    for i in range(n_matrices):
        angle = (i - (n_matrices - 1) / 2.0) * spacing_rad
        angles.append(angle)
    return angles


def create_volume(nx, ny, nz, device=DEVICE):
    return torch.full((nx, ny, nz), N0, dtype=DTYPE_REAL, device=device,
                      requires_grad=True)


def create_readout_params(device=DEVICE):
    bias = torch.tensor(1.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
    scale = torch.tensor(5.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
    return bias, scale


def forward_at_angle(volume, angle):
    E_in = make_input_field(volume.shape[0], volume.shape[1],
                            angle=angle, device=volume.device)
    return bpm_forward(volume, E_in)


def readout_at_angle(volume, angle, bias, scale, rows, cols):
    E_out = forward_at_angle(volume, angle)
    return readout_weights(E_out, bias, scale, rows=rows, cols=cols)


# ── Encoding ─────────────────────────────────────────────────────────────────

def encode_matrices_jointly(volume, W_targets, angles, biases, scales,
                             rows, cols, dn_max,
                             lr=DEFAULT_ENCODE_LR,
                             max_iter=DEFAULT_ENCODE_MAX_ITER,
                             patience=DEFAULT_ENCODE_PATIENCE,
                             convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
                             verbose=True):
    """
    Encode N matrices into the volume using progressive joint encoding.
    First encode matrix 0 alone, then jointly add each subsequent matrix
    while preserving all previously encoded ones.
    """
    N = len(W_targets)

    # Phase 1: encode first matrix alone
    if verbose:
        print(f"  Encoding matrix 0 at {math.degrees(angles[0]):.1f}° (solo)...")
    volume, biases[0], scales[0] = _encode_single(
        volume, W_targets[0], angles[0], biases[0], scales[0],
        rows, cols, dn_max, lr, max_iter, patience, convergence_mae, verbose)

    # Phase 2+: for each subsequent matrix, joint-encode preserving all previous
    for i in range(1, N):
        if verbose:
            print(f"  Encoding matrix {i} at {math.degrees(angles[i]):.1f}° "
                  f"(joint with {i} previous)...")
        volume, biases[i], scales[i] = _encode_joint_additive(
            volume, W_targets[:i+1], angles[:i+1],
            biases[:i+1], scales[:i+1],
            i, rows, cols, dn_max, lr, max_iter, patience, convergence_mae, verbose)

    return volume, biases, scales


def _encode_single(volume, W_target, angle, bias, scale,
                    rows, cols, dn_max,
                    lr, max_iter, patience, convergence_mae, verbose):
    if not volume.requires_grad:
        volume = volume.detach().requires_grad_(True)
    W_target = W_target.to(DEVICE)

    opt = torch.optim.Adam([
        {"params": [volume], "lr": lr},
        {"params": [bias, scale], "lr": lr * 10},
    ])

    best_mae = float("inf")
    best_state = None
    no_improve = 0

    for step in range(max_iter):
        opt.zero_grad()
        W_rec = readout_at_angle(volume, angle, bias, scale, rows, cols)
        loss = torch.nn.functional.mse_loss(W_rec, W_target)
        loss.backward()
        opt.step()

        with torch.no_grad():
            volume.clamp_(N0 - dn_max, N0 + dn_max)
            mae = (W_rec - W_target).abs().mean().item()

        if mae < best_mae:
            best_mae = mae
            best_state = (volume.detach().clone(), bias.detach().clone(), scale.detach().clone())
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (step % 500 == 0 or step == max_iter - 1):
            print(f"    step {step:5d} | MAE: {mae:.4f}")

        if mae < convergence_mae:
            if verbose: print(f"    converged at step {step} with MAE {mae:.4f}")
            break
        if no_improve >= patience:
            if verbose: print(f"    early stop at step {step} (best MAE {best_mae:.4f})")
            break

    if best_state:
        volume, bias, scale = best_state
    volume = volume.detach().requires_grad_(True)
    bias = bias.detach().requires_grad_(False)
    scale = scale.detach().requires_grad_(False)
    return volume, bias, scale


def _encode_joint_additive(volume, W_targets, angles, biases, scales,
                            new_idx, rows, cols, dn_max,
                            lr, max_iter, patience, convergence_mae, verbose):
    """Encode matrix new_idx while preserving all matrices 0..new_idx-1."""
    if not volume.requires_grad:
        volume = volume.detach().requires_grad_(True)

    new_bias = biases[new_idx].detach().requires_grad_(True)
    new_scale = scales[new_idx].detach().requires_grad_(True)

    opt = torch.optim.Adam([
        {"params": [volume], "lr": lr},
        {"params": [new_bias, new_scale], "lr": lr * 10},
    ])

    best_joint = float("inf")
    best_state = None
    no_improve = 0

    for step in range(max_iter):
        opt.zero_grad()
        total_loss = torch.tensor(0.0, device=DEVICE)
        maes = []

        for j in range(new_idx + 1):
            b = new_bias if j == new_idx else biases[j]
            s = new_scale if j == new_idx else scales[j]
            W_rec = readout_at_angle(volume, angles[j], b, s, rows, cols)
            total_loss = total_loss + torch.nn.functional.mse_loss(W_rec, W_targets[j].to(DEVICE))
            with torch.no_grad():
                maes.append((W_rec - W_targets[j].to(DEVICE)).abs().mean().item())

        total_loss.backward()
        opt.step()

        with torch.no_grad():
            volume.clamp_(N0 - dn_max, N0 + dn_max)

        joint_mae = max(maes)
        if joint_mae < best_joint:
            best_joint = joint_mae
            best_state = (volume.detach().clone(), new_bias.detach().clone(), new_scale.detach().clone())
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (step % 500 == 0 or step == max_iter - 1):
            mae_str = " | ".join(f"M{j}:{m:.4f}" for j, m in enumerate(maes))
            print(f"    step {step:5d} | {mae_str}")

        if all(m < convergence_mae for m in maes):
            if verbose: print(f"    joint converged at step {step}")
            break
        if no_improve >= patience:
            if verbose: print(f"    joint early stop at step {step} (best {best_joint:.4f})")
            break

    if best_state:
        volume, new_bias, new_scale = best_state
    volume = volume.detach().requires_grad_(True)
    new_bias = new_bias.detach().requires_grad_(False)
    new_scale = new_scale.detach().requires_grad_(False)
    return volume, new_bias, new_scale


# ── Targeted Update (N-matrix) ───────────────────────────────────────────────

def multi_targeted_update(volume, angles, biases, scales,
                           update_idx, changed_indices, new_values,
                           W_intendeds, rows, cols, dn_max,
                           alpha=DEFAULT_UPDATE_ALPHA, beta=DEFAULT_UPDATE_BETA,
                           lr=DEFAULT_UPDATE_LR, max_iter=DEFAULT_UPDATE_MAX_ITER,
                           patience=DEFAULT_UPDATE_PATIENCE,
                           convergence_mae=DEFAULT_UPDATE_CONVERGENCE_MAE):
    """
    Update matrix update_idx while preserving all other matrices.
    W_intendeds[i] is the current intended state of matrix i.
    """
    V = volume.detach().clone().requires_grad_(True)
    new_values_dev = new_values.to(DEVICE)

    changed_mask = torch.zeros(rows, cols, dtype=torch.bool, device=DEVICE)
    for r, c in changed_indices:
        changed_mask[r, c] = True
    unchanged_mask = ~changed_mask

    W_intended_update = W_intendeds[update_idx].to(DEVICE)

    opt = torch.optim.Adam([V], lr=lr)
    best_total = float("inf")
    no_improve = 0

    for step in range(max_iter):
        opt.zero_grad()

        # Loss on updated matrix
        W_up = readout_at_angle(V, angles[update_idx], biases[update_idx], scales[update_idx], rows, cols)
        loss_changed = torch.nn.functional.mse_loss(W_up[changed_mask], new_values_dev)
        loss_unchanged = torch.nn.functional.mse_loss(W_up[unchanged_mask], W_intended_update[unchanged_mask])

        # Preservation loss on all other matrices
        loss_preserve = torch.tensor(0.0, device=DEVICE)
        for j in range(len(angles)):
            if j == update_idx:
                continue
            W_j = readout_at_angle(V, angles[j], biases[j], scales[j], rows, cols)
            loss_preserve = loss_preserve + torch.nn.functional.mse_loss(W_j, W_intendeds[j].to(DEVICE))

        loss = alpha * loss_changed + beta * loss_unchanged + beta * loss_preserve
        loss.backward()
        opt.step()

        with torch.no_grad():
            V.clamp_(N0 - dn_max, N0 + dn_max)
            mae_changed = (W_up[changed_mask] - new_values_dev).abs().mean().item()
            mae_unchanged = (W_up[unchanged_mask] - W_intended_update[unchanged_mask]).abs().mean().item()
            total = mae_changed + mae_unchanged

        if total < best_total:
            best_total = total
            no_improve = 0
        else:
            no_improve += 1

        if mae_changed < convergence_mae and no_improve > 50:
            break
        if no_improve >= patience:
            break

    # NaN/Inf check
    if torch.isnan(loss) or torch.isinf(loss):
        print("CANARY_FIRED: NaN/Inf in update loss")
        sys.exit(1)

    V = V.detach().requires_grad_(True)
    return V


# ── Main Experiment ──────────────────────────────────────────────────────────

def run_phase4(args):
    t_start = time.time()
    N = args.n_matrices
    rows, cols = args.matrix_rows, args.matrix_cols
    nx, ny, nz = args.volume_nx, args.volume_ny, args.volume_nz
    spacing_deg = args.spacing_deg
    dn_max = args.dn_max
    max_iter = args.update_max_iter
    num_rounds = args.num_rounds
    k = args.weights_per_update
    seed = args.seed
    verbose = args.verbose

    angles = compute_angles(N, spacing_deg)
    angle_degs = [math.degrees(a) for a in angles]

    print("=" * 60)
    print(f"Phase 4: {args.exp_id}")
    print(f"  N matrices: {N}")
    print(f"  Matrix size: {rows}x{cols}")
    print(f"  Volume: {nx}x{ny}x{nz}")
    print(f"  Spacing: {spacing_deg}° | Angles: {[f'{a:.1f}' for a in angle_degs]}")
    print(f"  Dn max: ±{dn_max}")
    print(f"  Update max_iter: {max_iter}")
    print(f"  Rounds: {num_rounds}, k={k}/round/matrix")
    print(f"  Seed: {seed}")
    print("=" * 60)

    # Generate random matrices and update schedule
    torch.manual_seed(seed)
    W_inits = [torch.rand(rows, cols) * 2 - 1 for _ in range(N)]

    all_positions = [(r, c) for r in range(rows) for c in range(cols)]
    torch.manual_seed(seed + 1000)
    rounds_data = []
    for _ in range(num_rounds):
        round_updates = []
        for _ in range(N):
            perm = torch.randperm(len(all_positions))[:k]
            changed = [all_positions[p] for p in perm]
            new_vals = torch.rand(k) * 2 - 1
            round_updates.append({"changed": changed, "new_vals": new_vals})
        rounds_data.append(round_updates)

    # ── Encoding ──────────────────────────────────────────────────────────
    print("\n--- ENCODING ---")
    volume = create_volume(nx, ny, nz)
    biases = []
    scales = []
    for _ in range(N):
        b, s = create_readout_params()
        biases.append(b)
        scales.append(s)

    volume, biases, scales = encode_matrices_jointly(
        volume, W_inits, angles, biases, scales, rows, cols, dn_max, verbose=verbose)

    # Measure initial encoding MAE
    init_maes = []
    with torch.no_grad():
        for i in range(N):
            W_read = readout_at_angle(volume, angles[i], biases[i], scales[i], rows, cols)
            mae = (W_read - W_inits[i].to(DEVICE)).abs().mean().item()
            init_maes.append(mae)
            print(f"  Matrix {i} initial MAE: {mae:.6f}")

    # ── Interleaved Updates ───────────────────────────────────────────────
    print(f"\n--- UPDATES ({num_rounds} rounds) ---")
    W_intendeds = [W.clone().to(DEVICE) for W in W_inits]

    # History: per-matrix cumulative MAE per round
    cum_mae_history = [[] for _ in range(N)]  # cum_mae_history[i][round]
    cross_drift_history = []  # max cross-drift per round
    peak_vram_mb = 0.0

    for t in range(num_rounds):
        t_round_start = time.time()

        for i in range(N):
            rd = rounds_data[t][i]

            volume = multi_targeted_update(
                volume, angles, biases, scales,
                update_idx=i,
                changed_indices=rd["changed"],
                new_values=rd["new_vals"],
                W_intendeds=W_intendeds,
                rows=rows, cols=cols, dn_max=dn_max,
                max_iter=max_iter)

            # Update W_intended
            for idx, (r, c) in enumerate(rd["changed"]):
                W_intendeds[i][r, c] = rd["new_vals"][idx]

        # Measure cumulative MAE and cross-drift
        with torch.no_grad():
            W_reads = []
            for i in range(N):
                W_read = readout_at_angle(volume, angles[i], biases[i], scales[i], rows, cols)
                W_reads.append(W_read)
                mae = (W_read - W_intendeds[i]).abs().mean().item()
                cum_mae_history[i].append(mae)

            # Cross-drift: max MAE between any pair of intended vs actual
            max_cross = 0.0
            for i in range(N):
                for j in range(N):
                    if i == j:
                        continue
                    # How much did matrix j drift from its intended?
                    # (already captured in cum_mae). Cross-drift = cum_mae of non-updated matrices
                    # But more specifically: deviation of j's readout from j's intended
                    pass
                max_cross = max(max_cross, cum_mae_history[i][-1])
            cross_drift_history.append(max_cross)

        # Track VRAM
        if torch.cuda.is_available():
            vram = torch.cuda.max_memory_allocated() / 1e6
            peak_vram_mb = max(peak_vram_mb, vram)

        round_time = time.time() - t_round_start

        if verbose and (t % 5 == 0 or t == num_rounds - 1):
            mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
            print(f"  Round {t:3d} | {mae_str} | {round_time:.1f}s")

        # ── Canary checks ─────────────────────────────────────────────
        for i in range(N):
            if cum_mae_history[i][-1] > CANARY_MAE_MAX:
                print(f"CANARY_FIRED: matrix {i} cum_mae={cum_mae_history[i][-1]:.6f} > {CANARY_MAE_MAX}")
                sys.exit(1)
            if t == 0 and cum_mae_history[i][-1] == 0.0:
                print(f"CANARY_FIRED: matrix {i} MAE=0.0 after round 1 (likely bug)")
                sys.exit(1)

        if peak_vram_mb > CANARY_PEAK_VRAM_MB:
            print(f"CANARY_FIRED: peak_vram={peak_vram_mb:.0f}MB > {CANARY_PEAK_VRAM_MB}MB")
            sys.exit(1)

        elapsed = time.time() - t_start
        if args.long_run_canary:
            if round_time > CANARY_PER_ROUND_TIME_S:
                print(f"CANARY_FIRED: round_time={round_time:.0f}s > {CANARY_PER_ROUND_TIME_S}s")
                sys.exit(1)
        else:
            if elapsed > CANARY_TOTAL_TIME_S:
                print(f"CANARY_FIRED: total_time={elapsed:.0f}s > {CANARY_TOTAL_TIME_S}s")
                sys.exit(1)

        # Checkpointing
        if args.checkpoint_interval > 0 and (t + 1) % args.checkpoint_interval == 0:
            ckpt = {
                "round": t,
                "volume": volume.detach().cpu(),
                "W_intendeds": [W.cpu() for W in W_intendeds],
                "cum_mae_history": cum_mae_history,
                "biases": [b.cpu() for b in biases],
                "scales": [s.cpu() for s in scales],
            }
            ckpt_path = f"results/phase4/checkpoints/{args.exp_id}_round{t+1}.pt"
            torch.save(ckpt, ckpt_path)
            if verbose:
                print(f"  [checkpoint saved: {ckpt_path}]")

    # ── Final metrics ─────────────────────────────────────────────────────
    total_time = time.time() - t_start

    final_maes = [cum_mae_history[i][-1] for i in range(N)]
    worst_mae = max(final_maes)
    mean_mae = sum(final_maes) / N
    std_mae = (sum((m - mean_mae)**2 for m in final_maes) / N) ** 0.5

    # Cross-drift: compute pairwise
    with torch.no_grad():
        max_cross_drift = 0.0
        for i in range(N):
            for j in range(i+1, N):
                # Read matrix j at angle i (wrong angle) — shouldn't be meaningful
                # Instead: cross-drift is how much updating matrix i affected matrix j
                # Already captured in cum_mae of j. Use max cum_mae as proxy.
                pass
        max_cross_drift = max(final_maes)  # Simplified: worst MAE captures drift

    status = "OK"

    print("\n---")
    print(f"n_matrices:               {N}")
    print(f"matrix_size:              {rows}x{cols}")
    print(f"volume_size:              {nx}x{ny}x{nz}")
    print(f"spacing_deg:              {spacing_deg}")
    print(f"max_iter:                 {max_iter}")
    print(f"num_rounds:               {num_rounds}")
    print(f"worst_cum_mae:            {worst_mae:.6f}")
    print(f"mean_cum_mae:             {mean_mae:.6f}")
    print(f"std_cum_mae:              {std_mae:.6f}")
    print(f"per_matrix_cum_mae:       [{', '.join(f'{m:.6f}' for m in final_maes)}]")
    print(f"per_matrix_init_mae:      [{', '.join(f'{m:.6f}' for m in init_maes)}]")
    print(f"cross_drift_max:          {max_cross_drift:.6f}")
    print(f"peak_vram_mb:             {peak_vram_mb:.1f}")
    print(f"total_time_s:             {total_time:.1f}")
    print(f"status:                   {status}")

    # Save per-round MAE history for plotting
    history_path = f"results/phase4/{args.exp_id}_history.json"
    with open(history_path, "w") as f:
        json.dump({
            "cum_mae_history": cum_mae_history,
            "init_maes": init_maes,
            "final_maes": final_maes,
            "args": vars(args),
        }, f, indent=2)
    print(f"\nHistory saved: {history_path}")

    return {
        "worst_mae": worst_mae,
        "mean_mae": mean_mae,
        "std_mae": std_mae,
        "final_maes": final_maes,
        "init_maes": init_maes,
        "peak_vram_mb": peak_vram_mb,
        "total_time_s": total_time,
        "status": status,
        "cum_mae_history": cum_mae_history,
    }


if __name__ == "__main__":
    args = parse_args()
    os.makedirs("results/phase4", exist_ok=True)
    os.makedirs("results/phase4/checkpoints", exist_ok=True)
    run_phase4(args)
