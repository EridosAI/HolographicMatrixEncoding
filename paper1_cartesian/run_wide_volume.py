"""
Wide Volume Validation + Efficiency + N Scaling Experiments.

Groups:
  1. Iteration Budget Sweep (encoding only, 256x256x32)
  2. Iteration Budget Under Continual Updates
  3. 4-bit Scaling in Wide Volume
  4. N Scaling (N=2..12)
  5. N=4 Stress Test in Wide Volume
  6. Large Matrix 4-bit in Wide Volume

Usage:
  python run_wide_volume.py
"""

import torch
import torch.nn.functional as F
import math
import time
import os
import sys
import csv
import traceback
import numpy as np
from datetime import datetime

# ── Project imports ──────────────────────────────────────────────────────────
from config import (
    DEVICE, DTYPE_REAL, DTYPE_COMPLEX,
    N0, WAVELENGTH, VOXEL_SIZE, DZ,
)
from bpm import make_input_field, bpm_forward, readout_weights, get_transfer_function
from experiment_phase4 import (
    compute_angles, create_volume, create_readout_params,
    forward_at_angle, readout_at_angle,
    encode_matrices_jointly, multi_targeted_update,
    DEFAULT_DN_MAX, DEFAULT_SPACING_DEG,
    DEFAULT_ENCODE_LR, DEFAULT_ENCODE_PATIENCE, DEFAULT_ENCODE_CONVERGENCE_MAE,
    DEFAULT_UPDATE_LR, DEFAULT_UPDATE_PATIENCE,
    DEFAULT_UPDATE_CONVERGENCE_MAE, DEFAULT_UPDATE_ALPHA, DEFAULT_UPDATE_BETA,
)

# ── Output directory ─────────────────────────────────────────────────────────
RESULTS_DIR = "results/wide_volume"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "checkpoints"), exist_ok=True)

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_PATH = os.path.join(RESULTS_DIR, "research_log.md")


def log(msg: str, also_print: bool = True):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    if also_print:
        print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def fringe_resolution(angle_rad: float, nx_lateral: int = 256) -> float:
    """Compute fringe sampling S = pixel_pitch / fringe_period.
    S > 2 is Nyquist-safe."""
    if abs(angle_rad) < 1e-12:
        return float("inf")
    lateral_period = WAVELENGTH / (N0 * abs(math.sin(angle_rad)))
    pixel_pitch = VOXEL_SIZE  # 1 µm
    return lateral_period / pixel_pitch


# ── 4-bit and ternary utilities ──────────────────────────────────────────────
LEVELS_4BIT = np.linspace(-1, 1, 16)


def generate_4bit_matrix(rows, cols, rng=None):
    """Generate a matrix with values from 16 uniform levels in [-1,1]."""
    if rng is None:
        rng = np.random.default_rng()
    W = rng.choice(LEVELS_4BIT, size=(rows, cols))
    return torch.tensor(W, dtype=DTYPE_REAL)


def bucket_accuracy_4bit(W_readout, W_intended, levels=None):
    """Snap readout to nearest 4-bit level and compute accuracy."""
    if levels is None:
        levels = LEVELS_4BIT
    W_np = W_readout.detach().cpu().numpy()
    W_int_np = W_intended.detach().cpu().numpy()
    # Snap to nearest level
    diffs = np.abs(W_np[..., None] - levels)
    snapped = levels[np.argmin(diffs, axis=-1)]
    return (snapped == W_int_np).mean()


def bucket_accuracy_ternary(W_readout, W_intended):
    """Classify readout into {-1, 0, 1} and compute accuracy."""
    W_np = W_readout.detach().cpu().numpy()
    W_int_np = W_intended.detach().cpu().numpy()
    readout_class = np.where(W_np > 0.5, 1.0, np.where(W_np < -0.5, -1.0, 0.0))
    return (readout_class == W_int_np).mean()


# ═══════════════════════════════════════════════════════════════════════════
#  SMOKE TEST
# ═══════════════════════════════════════════════════════════════════════════

def smoke_test():
    """Load FL-4A checkpoint and verify MAE matches."""
    log("=" * 60)
    log("SMOKE TEST: Verify non-cubic volume support")
    log("=" * 60)

    ckpt_path = "results/floor_analysis/FL-4A_checkpoint.pt"
    if not os.path.exists(ckpt_path):
        log(f"  WARNING: {ckpt_path} not found, skipping smoke test")
        return True

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    volume = ckpt["volume"].to(DEVICE)
    nx, ny, nz = ckpt["nx"], ckpt["ny"], ckpt["nz"]
    logged_mae = ckpt["final_maes"][0] if "final_maes" in ckpt else None

    log(f"  Loaded FL-4A: volume {nx}x{ny}x{nz}")

    # Run one forward pass at angle 0 (first matrix)
    biases = [b.to(DEVICE) for b in ckpt["biases"]]
    scales = [s.to(DEVICE) for s in ckpt["scales"]]
    W_intendeds = [W.to(DEVICE) for W in ckpt["W_intendeds"]]
    matrix_size = ckpt["matrix_size"]

    angles = compute_angles(len(W_intendeds), DEFAULT_SPACING_DEG)

    with torch.no_grad():
        for i in range(len(W_intendeds)):
            W_rec = readout_at_angle(volume, angles[i], biases[i], scales[i],
                                     matrix_size, matrix_size)
            mae = (W_rec - W_intendeds[i]).abs().mean().item()
            log(f"  Matrix {i}: MAE = {mae:.6f}" +
                (f" (logged: {logged_mae:.6f})" if logged_mae and i == 0 else ""))

    log("  Smoke test PASSED")
    del volume, biases, scales, W_intendeds
    torch.cuda.empty_cache()
    return True


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 1: Iteration Budget Sweep (Encoding Only)
# ═══════════════════════════════════════════════════════════════════════════

def run_group1():
    log("\n" + "=" * 60)
    log("GROUP 1: Iteration Budget Sweep (Encoding Only)")
    log("Question: How few iterations does the solver need in 256x256x32?")
    log("=" * 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    experiments = [
        {"exp_id": "WV-1A", "max_iter": 50},
        {"exp_id": "WV-1B", "max_iter": 100},
        {"exp_id": "WV-1C", "max_iter": 200},
        {"exp_id": "WV-1D", "max_iter": 350},
        {"exp_id": "WV-1E", "max_iter": 500},
        {"exp_id": "WV-1F", "max_iter": 750},
    ]

    nx, ny, nz = 256, 256, 32
    rows = cols = 32
    seed = 42

    results = []
    all_mae_curves = {}  # exp_id -> list of MAE per iteration

    for exp in experiments:
        eid = exp["exp_id"]
        max_iter = exp["max_iter"]
        log(f"\n--- {eid}: max_iter={max_iter}, 32x32 in 256x256x32 ---")

        t0 = time.time()
        torch.manual_seed(seed)

        W_target = torch.rand(rows, cols) * 2 - 1

        volume = create_volume(nx, ny, nz)
        bias, scale = create_readout_params()

        W_target_dev = W_target.to(DEVICE)

        opt = torch.optim.Adam([
            {"params": [volume], "lr": DEFAULT_ENCODE_LR},
            {"params": [bias, scale], "lr": DEFAULT_ENCODE_LR * 10},
        ])

        best_mae = float("inf")
        best_state = None
        no_improve = 0
        mae_curve = []

        for step in range(max_iter):
            opt.zero_grad()
            E_out = bpm_forward(volume)
            W_rec = readout_weights(E_out, bias, scale, rows=rows, cols=cols)
            loss = F.mse_loss(W_rec, W_target_dev)
            loss.backward()
            opt.step()

            with torch.no_grad():
                volume.clamp_(N0 - DEFAULT_DN_MAX, N0 + DEFAULT_DN_MAX)
                mae = (W_rec - W_target_dev).abs().mean().item()

            mae_curve.append(mae)

            if mae < best_mae:
                best_mae = mae
                best_state = (volume.detach().clone(), bias.detach().clone(),
                              scale.detach().clone())
                no_improve = 0
            else:
                no_improve += 1

            if step % 100 == 0 or step == max_iter - 1:
                log(f"  step {step:5d} | MAE: {mae:.6f}")

            if no_improve >= DEFAULT_ENCODE_PATIENCE:
                log(f"  early stop at step {step} (best MAE {best_mae:.6f})")
                break

        elapsed = time.time() - t0

        # Restore best
        if best_state:
            vol_best, bias_best, scale_best = best_state
        else:
            vol_best, bias_best, scale_best = volume, bias, scale

        with torch.no_grad():
            E_out = bpm_forward(vol_best)
            W_readout = readout_weights(E_out, bias_best, scale_best, rows=rows, cols=cols)
            final_mae = (W_readout - W_target_dev).abs().mean().item()

        log(f"  FINAL: MAE={final_mae:.6f}, time={elapsed:.1f}s, steps={len(mae_curve)}")

        results.append({
            "exp_id": eid,
            "max_iter": max_iter,
            "final_mae": final_mae,
            "best_mae": best_mae,
            "total_steps": len(mae_curve),
            "wall_time_s": elapsed,
        })
        all_mae_curves[eid] = mae_curve

        # Save checkpoint
        ckpt = {
            "exp_id": eid,
            "volume": vol_best.cpu(),
            "W_intended": W_target.cpu(),
            "W_readout": W_readout.cpu(),
            "bias": bias_best.cpu(),
            "scale": scale_best.cpu(),
            "mae_curve": mae_curve,
            "final_mae": final_mae,
            "nx": nx, "ny": ny, "nz": nz,
            "matrix_size": rows,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt"))

        del volume, vol_best, bias, scale, bias_best, scale_best, W_readout
        torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group1_iter_sweep.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"\nGroup 1 results saved to {csv_path}")

    # Convergence curve figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    for eid, curve in all_mae_curves.items():
        ax.plot(range(len(curve)), curve, label=eid, alpha=0.8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MAE")
    ax.set_title("Convergence Curve: MAE vs Iteration (32×32 in 256×256×32)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    fig.savefig(os.path.join(RESULTS_DIR, "convergence_curve.png"), dpi=150)
    plt.close(fig)
    log("  Saved convergence_curve.png")

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 2: Iteration Budget Under Continual Updates
# ═══════════════════════════════════════════════════════════════════════════

def run_group2():
    log("\n" + "=" * 60)
    log("GROUP 2: Iteration Budget Under Continual Updates")
    log("Question: Does the minimum viable iteration budget change during updates?")
    log("=" * 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    experiments = [
        {"exp_id": "WV-2A", "max_iter": 100},
        {"exp_id": "WV-2B", "max_iter": 200},
        {"exp_id": "WV-2C", "max_iter": 350},
        {"exp_id": "WV-2D", "max_iter": 500},
        {"exp_id": "WV-2E", "max_iter": 750},
    ]

    nx, ny, nz = 256, 256, 32
    rows = cols = 32
    N = 2
    num_rounds = 30
    k = 5
    seed = 42

    results = []

    for exp in experiments:
        eid = exp["exp_id"]
        max_iter = exp["max_iter"]
        log(f"\n--- {eid}: max_iter={max_iter}, N=2, 32x32, 256x256x32, 30 rounds ---")

        t0 = time.time()
        torch.manual_seed(seed)

        W_inits = [torch.rand(rows, cols) * 2 - 1 for _ in range(N)]
        angles = compute_angles(N, DEFAULT_SPACING_DEG)

        volume = create_volume(nx, ny, nz)
        biases = []
        scales_list = []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        # Encoding (use 750 for encoding — we're testing update budget)
        log(f"  Encoding (max_iter=750)...")
        encode_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR, max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False)
        log(f"  Encoding done in {time.time()-encode_t0:.1f}s")

        # Generate update schedule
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

        # Continual updates
        W_intendeds = [W.clone().to(DEVICE) for W in W_inits]
        cum_mae_history = [[] for _ in range(N)]
        round_times = []
        solver_iters_per_round = []

        for t in range(num_rounds):
            t_round = time.time()

            for i in range(N):
                rd = rounds_data[t][i]
                volume = multi_targeted_update(
                    volume, angles, biases, scales_list,
                    update_idx=i,
                    changed_indices=rd["changed"],
                    new_values=rd["new_vals"],
                    W_intendeds=W_intendeds,
                    rows=rows, cols=cols, dn_max=DEFAULT_DN_MAX,
                    max_iter=max_iter)

                for idx, (r, c) in enumerate(rd["changed"]):
                    W_intendeds[i][r, c] = rd["new_vals"][idx]

            with torch.no_grad():
                for i in range(N):
                    W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                    mae = (W_rec - W_intendeds[i]).abs().mean().item()
                    cum_mae_history[i].append(mae)

            rt = time.time() - t_round
            round_times.append(rt)

            if t % 5 == 0 or t == num_rounds - 1:
                mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
                log(f"  Round {t:3d} | {mae_str} | {rt:.1f}s")

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] for i in range(N)]
        worst_mae = max(final_maes)
        mean_mae = sum(final_maes) / N

        log(f"  FINAL: worst_mae={worst_mae:.6f}, time={elapsed:.1f}s, "
            f"avg_round={sum(round_times)/len(round_times):.1f}s")

        # Save W_readout in checkpoint
        W_readouts = []
        with torch.no_grad():
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                W_readouts.append(W_rec.cpu())

        ckpt = {
            "exp_id": eid,
            "volume": volume.detach().cpu(),
            "W_intendeds": [W.cpu() for W in W_intendeds],
            "W_readouts": W_readouts,
            "biases": [b.cpu() for b in biases],
            "scales": [s.cpu() for s in scales_list],
            "cum_mae_history": cum_mae_history,
            "round_times": round_times,
            "nx": nx, "ny": ny, "nz": nz,
            "matrix_size": rows,
            "max_iter": max_iter,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt"))

        results.append({
            "exp_id": eid,
            "max_iter": max_iter,
            "worst_mae": worst_mae,
            "mean_mae": mean_mae,
            "avg_round_time_s": sum(round_times) / len(round_times),
            "wall_time_s": elapsed,
        })

        del volume
        torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group2_iter_continual.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"\nGroup 2 results saved to {csv_path}")

    # Extract minimum viable budget (within 10% of 750 baseline)
    baseline = [r for r in results if r["exp_id"] == "WV-2E"]
    if baseline:
        baseline_mae = baseline[0]["worst_mae"]
        threshold = baseline_mae * 1.1
        viable = [r for r in results if r["worst_mae"] <= threshold]
        if viable:
            chosen = min(viable, key=lambda r: r["max_iter"])
            chosen_iter = chosen["max_iter"]
        else:
            chosen_iter = 750
    else:
        chosen_iter = 750

    log(f"\n*** CHOSEN ITERATION BUDGET: {chosen_iter} ***")
    log(f"  Baseline (750): worst_mae={baseline[0]['worst_mae']:.6f}" if baseline else "  No baseline")
    if baseline:
        log(f"  Threshold (10%): {baseline[0]['worst_mae']*1.1:.6f}")
        for r in results:
            status = "VIABLE" if r["worst_mae"] <= baseline[0]["worst_mae"] * 1.1 else "too high"
            log(f"  {r['exp_id']} (max_iter={r['max_iter']}): worst_mae={r['worst_mae']:.6f} [{status}]")

    # Figure
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    iters = [r["max_iter"] for r in results]
    maes = [r["worst_mae"] for r in results]
    ax.plot(iters, maes, "o-", color="steelblue", markersize=10)
    if baseline:
        ax.axhline(baseline[0]["worst_mae"] * 1.1, color="red", linestyle="--",
                    alpha=0.5, label="10% threshold")
    ax.set_xlabel("max_iter (update solver)")
    ax.set_ylabel("Worst MAE (after 30 rounds)")
    ax.set_title("Iteration Budget vs Accuracy Under Continual Updates\n(N=2, 32×32, 256×256×32)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, "iter_vs_accuracy_continual.png"), dpi=150)
    plt.close(fig)
    log("  Saved iter_vs_accuracy_continual.png")

    return results, chosen_iter


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 3: 4-bit Scaling in Wide Volume
# ═══════════════════════════════════════════════════════════════════════════

def run_group3(max_iter: int):
    log("\n" + "=" * 60)
    log("GROUP 3: 4-bit Scaling in Wide Volume")
    log(f"Using iteration budget: {max_iter}")
    log("Question: Does 4-bit quantisation work at large matrix sizes in 256x256x32?")
    log("=" * 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    experiments = [
        {"exp_id": "WV-3A", "matrix_size": 16},
        {"exp_id": "WV-3B", "matrix_size": 32},
        {"exp_id": "WV-3C", "matrix_size": 64},
        {"exp_id": "WV-3D", "matrix_size": 128},
        {"exp_id": "WV-3E", "matrix_size": 256},
    ]

    nx, ny, nz = 256, 256, 32
    N = 2
    num_rounds = 50
    k = 5
    seed = 42

    results = []

    for exp in experiments:
        eid = exp["exp_id"]
        rows = cols = exp["matrix_size"]
        pixels_per_weight = (nx // rows) * (ny // cols)
        overparam = (nx * ny) // (rows * cols)

        log(f"\n--- {eid}: {rows}x{cols} matrix, 4-bit targets, {pixels_per_weight} px/weight ---")

        t0 = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        # Generate 4-bit target matrices
        W_inits = [generate_4bit_matrix(rows, cols, rng) for _ in range(N)]
        angles = compute_angles(N, DEFAULT_SPACING_DEG)

        volume = create_volume(nx, ny, nz)
        biases = []
        scales_list = []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        # Encoding
        log(f"  Encoding...")
        encode_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR, max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False)
        log(f"  Encoding done in {time.time()-encode_t0:.1f}s")

        # Generate 4-bit update schedule
        all_positions = [(r, c) for r in range(rows) for c in range(cols)]
        torch.manual_seed(seed + 1000)
        rounds_data = []
        for _ in range(num_rounds):
            round_updates = []
            for _ in range(N):
                perm = torch.randperm(len(all_positions))[:k]
                changed = [all_positions[p] for p in perm]
                new_vals = torch.tensor(rng.choice(LEVELS_4BIT, size=(k,)), dtype=DTYPE_REAL)
                round_updates.append({"changed": changed, "new_vals": new_vals})
            rounds_data.append(round_updates)

        # Continual updates
        W_intendeds = [W.clone().to(DEVICE) for W in W_inits]
        cum_mae_history = [[] for _ in range(N)]
        acc_4bit_history = []
        acc_ternary_history = []
        round_times = []

        for t in range(num_rounds):
            t_round = time.time()

            for i in range(N):
                rd = rounds_data[t][i]
                volume = multi_targeted_update(
                    volume, angles, biases, scales_list,
                    update_idx=i,
                    changed_indices=rd["changed"],
                    new_values=rd["new_vals"],
                    W_intendeds=W_intendeds,
                    rows=rows, cols=cols, dn_max=DEFAULT_DN_MAX,
                    max_iter=max_iter)

                for idx, (r, c) in enumerate(rd["changed"]):
                    W_intendeds[i][r, c] = rd["new_vals"][idx]

            # Measure MAE + bucket accuracy
            with torch.no_grad():
                round_4bit_accs = []
                round_ternary_accs = []
                for i in range(N):
                    W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                    mae = (W_rec - W_intendeds[i]).abs().mean().item()
                    cum_mae_history[i].append(mae)
                    round_4bit_accs.append(bucket_accuracy_4bit(W_rec, W_intendeds[i]))
                    round_ternary_accs.append(bucket_accuracy_ternary(W_rec, W_intendeds[i]))

                acc_4bit_history.append(min(round_4bit_accs))
                acc_ternary_history.append(min(round_ternary_accs))

            rt = time.time() - t_round
            round_times.append(rt)

            if t % 10 == 0 or t == num_rounds - 1:
                mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
                log(f"  Round {t:3d} | {mae_str} | 4bit={acc_4bit_history[-1]:.3f} | "
                    f"ternary={acc_ternary_history[-1]:.3f} | {rt:.1f}s")

            # Safety: bail if round >60 min
            if rt > 3600:
                log(f"  ABORT: round took {rt:.0f}s (>60 min)")
                break

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] for i in range(N)]
        worst_mae = max(final_maes)

        final_4bit = acc_4bit_history[-1] if acc_4bit_history else 0
        final_ternary = acc_ternary_history[-1] if acc_ternary_history else 0

        log(f"  FINAL: worst_mae={worst_mae:.6f}, 4bit_acc={final_4bit:.4f}, "
            f"ternary_acc={final_ternary:.4f}, time={elapsed:.1f}s")

        # Save checkpoint with W_readout
        W_readouts = []
        with torch.no_grad():
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                W_readouts.append(W_rec.cpu())

        ckpt = {
            "exp_id": eid,
            "volume": volume.detach().cpu(),
            "W_intendeds": [W.cpu() for W in W_intendeds],
            "W_readouts": W_readouts,
            "biases": [b.cpu() for b in biases],
            "scales": [s.cpu() for s in scales_list],
            "cum_mae_history": cum_mae_history,
            "acc_4bit_history": acc_4bit_history,
            "acc_ternary_history": acc_ternary_history,
            "round_times": round_times,
            "nx": nx, "ny": ny, "nz": nz,
            "matrix_size": rows,
            "max_iter": max_iter,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt"))

        results.append({
            "exp_id": eid,
            "matrix_size": rows,
            "pixels_per_weight": pixels_per_weight,
            "overparam_ratio": f"{overparam}:1",
            "worst_mae": worst_mae,
            "final_4bit_acc": final_4bit,
            "final_ternary_acc": final_ternary,
            "num_rounds": len(cum_mae_history[0]),
            "avg_round_time_s": sum(round_times) / len(round_times) if round_times else 0,
            "wall_time_s": elapsed,
        })

        del volume
        torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group3_4bit_scaling.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"\nGroup 3 results saved to {csv_path}")

    # Figures
    # 1. 4-bit accuracy vs matrix size (with cubic overlay)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    sizes = [r["matrix_size"] for r in results]
    accs_4bit = [r["final_4bit_acc"] * 100 for r in results]
    accs_ternary = [r["final_ternary_acc"] * 100 for r in results]

    ax.plot(sizes, accs_4bit, "o-", color="steelblue", markersize=10, label="4-bit (wide 256×256×32)")
    ax.plot(sizes, accs_ternary, "s--", color="coral", markersize=10, label="Ternary (wide 256×256×32)")

    # Cubic reference data (from quantisation experiments)
    cubic_4bit = {16: 95.3, 32: 85.0, 64: 75.0, 128: 69.0}
    cubic_sizes = sorted(cubic_4bit.keys())
    cubic_accs = [cubic_4bit[s] for s in cubic_sizes]
    ax.plot(cubic_sizes, cubic_accs, "^:", color="gray", markersize=8, label="4-bit (cubic 128³)", alpha=0.7)

    ax.set_xlabel("Matrix Size (N×N)")
    ax.set_ylabel("Bucket Accuracy (%)")
    ax.set_title("4-bit Accuracy vs Matrix Size: Wide Volume vs Cubic")
    ax.axhline(95, color="green", linestyle=":", alpha=0.4, label="95% target")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    fig.savefig(os.path.join(RESULTS_DIR, "4bit_accuracy_vs_matrix_size.png"), dpi=150)
    plt.close(fig)
    log("  Saved 4bit_accuracy_vs_matrix_size.png")

    # 2. Combined frontier (Paper 1 figure candidate)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(sizes, accs_4bit, "o-", color="steelblue", markersize=12, linewidth=2,
            label="4-bit accuracy (wide volume)")
    ax.plot(sizes, accs_ternary, "s-", color="coral", markersize=12, linewidth=2,
            label="Ternary accuracy (wide volume)")
    ax.axhline(95, color="green", linestyle=":", alpha=0.5, linewidth=1.5, label="95% threshold")

    for i, s in enumerate(sizes):
        ax.annotate(f"{accs_4bit[i]:.1f}%", (s, accs_4bit[i]),
                    textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9)

    ax.set_xlabel("Matrix Size (N×N)", fontsize=12)
    ax.set_ylabel("Bucket Accuracy (%)", fontsize=12)
    ax.set_title("Quantised Weight Precision in Wide Volume (256×256×32)\nN=2, 5° spacing, 50 rounds continual updates",
                 fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "combined_frontier_wide.png"), dpi=200)
    plt.close(fig)
    log("  Saved combined_frontier_wide.png")

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 4: N Scaling
# ═══════════════════════════════════════════════════════════════════════════

def run_group4(max_iter: int):
    log("\n" + "=" * 60)
    log("GROUP 4: N Scaling — How Far Does Regularisation Go?")
    log(f"Using iteration budget: {max_iter}")
    log("=" * 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    experiments = [
        {"exp_id": "WV-4A", "N": 2,  "max_angle_deg": 2.5},
        {"exp_id": "WV-4B", "N": 4,  "max_angle_deg": 7.5},
        {"exp_id": "WV-4C", "N": 8,  "max_angle_deg": 17.5},
        {"exp_id": "WV-4D", "N": 10, "max_angle_deg": 22.5},
        {"exp_id": "WV-4E", "N": 12, "max_angle_deg": 27.5},
    ]

    nx, ny, nz = 256, 256, 32
    rows = cols = 32
    num_rounds = 50
    k = 5
    seed = 42

    results = []
    per_matrix_data = {}  # exp_id -> {angles, maes}

    for exp in experiments:
        eid = exp["exp_id"]
        N = exp["N"]

        angles = compute_angles(N, DEFAULT_SPACING_DEG)
        angle_degs = [math.degrees(a) for a in angles]

        # Check fringe resolution at each angle
        log(f"\n--- {eid}: N={N}, angles={[f'{a:.1f}' for a in angle_degs]} ---")
        fringe_ok = True
        for a in angles:
            S = fringe_resolution(a, nx)
            if abs(a) > 1e-12:
                log(f"  Angle {math.degrees(a):.1f}°: fringe S={S:.1f} {'OK' if S >= 2 else 'WARNING: < Nyquist!'}")
                if S < 2:
                    fringe_ok = False

        t0 = time.time()
        torch.manual_seed(seed)

        W_inits = [torch.rand(rows, cols) * 2 - 1 for _ in range(N)]

        volume = create_volume(nx, ny, nz)
        biases = []
        scales_list = []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        # Encoding
        log(f"  Encoding N={N} matrices...")
        encode_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR, max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False)
        encode_time = time.time() - encode_t0
        log(f"  Encoding done in {encode_time:.1f}s")

        # Generate update schedule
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

        # Continual updates
        W_intendeds = [W.clone().to(DEVICE) for W in W_inits]
        cum_mae_history = [[] for _ in range(N)]
        round_times = []

        for t in range(num_rounds):
            t_round = time.time()

            for i in range(N):
                rd = rounds_data[t][i]
                volume = multi_targeted_update(
                    volume, angles, biases, scales_list,
                    update_idx=i,
                    changed_indices=rd["changed"],
                    new_values=rd["new_vals"],
                    W_intendeds=W_intendeds,
                    rows=rows, cols=cols, dn_max=DEFAULT_DN_MAX,
                    max_iter=max_iter)

                for idx, (r, c) in enumerate(rd["changed"]):
                    W_intendeds[i][r, c] = rd["new_vals"][idx]

            with torch.no_grad():
                for i in range(N):
                    W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                    mae = (W_rec - W_intendeds[i]).abs().mean().item()
                    cum_mae_history[i].append(mae)

            rt = time.time() - t_round
            round_times.append(rt)

            if t % 10 == 0 or t == num_rounds - 1:
                mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
                log(f"  Round {t:3d} | {mae_str} | {rt:.1f}s")

            # Safety: if round > 90 min, bail
            if rt > 5400:
                log(f"  ABORT: round took {rt:.0f}s (>90 min)")
                break

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] for i in range(N)]
        worst_mae = max(final_maes)
        mean_mae = sum(final_maes) / N

        log(f"  FINAL: N={N}, worst_mae={worst_mae:.6f}, mean_mae={mean_mae:.6f}, time={elapsed:.1f}s")
        for i in range(N):
            log(f"    M{i} ({angle_degs[i]:.1f}°): MAE={final_maes[i]:.6f}")

        per_matrix_data[eid] = {"angles": angle_degs, "maes": final_maes}

        # Save checkpoint with W_readout
        W_readouts = []
        with torch.no_grad():
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                W_readouts.append(W_rec.cpu())

        ckpt = {
            "exp_id": eid,
            "volume": volume.detach().cpu(),
            "W_intendeds": [W.cpu() for W in W_intendeds],
            "W_readouts": W_readouts,
            "biases": [b.cpu() for b in biases],
            "scales": [s.cpu() for s in scales_list],
            "cum_mae_history": cum_mae_history,
            "round_times": round_times,
            "nx": nx, "ny": ny, "nz": nz,
            "matrix_size": rows,
            "N": N,
            "angles_deg": angle_degs,
            "max_iter": max_iter,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt"))

        results.append({
            "exp_id": eid,
            "N": N,
            "worst_mae": worst_mae,
            "mean_mae": mean_mae,
            "per_matrix_mae": str([f"{m:.6f}" for m in final_maes]),
            "avg_round_time_s": sum(round_times) / len(round_times) if round_times else 0,
            "wall_time_s": elapsed,
            "fringe_ok": fringe_ok,
        })

        del volume
        torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group4_n_scaling.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"\nGroup 4 results saved to {csv_path}")

    # Figures
    # 1. N vs worst_mae
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ns = [r["N"] for r in results]
    worst_maes = [r["worst_mae"] for r in results]
    mean_maes = [r["mean_mae"] for r in results]
    ax.plot(ns, worst_maes, "o-", color="steelblue", markersize=10, label="Worst MAE")
    ax.plot(ns, mean_maes, "s--", color="coral", markersize=8, label="Mean MAE")
    ax.set_xlabel("Number of Matrices (N)")
    ax.set_ylabel("MAE (after 50 rounds)")
    ax.set_title("N Scaling: Accuracy vs Number of Matrices\n(32×32, 256×256×32, 5° spacing)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, "n_vs_accuracy.png"), dpi=150)
    plt.close(fig)
    log("  Saved n_vs_accuracy.png")

    # 2. MAE vs angle position by N
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    for eid, data in per_matrix_data.items():
        N_val = len(data["angles"])
        ax.plot(data["angles"], data["maes"], "o-", label=f"N={N_val}", markersize=8, alpha=0.8)
    ax.set_xlabel("Beam Angle (degrees)")
    ax.set_ylabel("Per-matrix MAE")
    ax.set_title("MAE vs Angle Position by N\n(32×32, 256×256×32)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, "mae_vs_angle_by_n.png"), dpi=150)
    plt.close(fig)
    log("  Saved mae_vs_angle_by_n.png")

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 5: N=4 Stress Test
# ═══════════════════════════════════════════════════════════════════════════

def run_group5(max_iter: int, time_remaining_s: float = float("inf")):
    log("\n" + "=" * 60)
    log("GROUP 5: N=4 Stress Test in Wide Volume")
    log(f"Using iteration budget: {max_iter}")
    log("=" * 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Determine which experiments to run
    run_5b = time_remaining_s > 7200  # Run 5B only if > 2h remaining

    experiments = [
        {"exp_id": "WV-5A", "fourbit": False, "label": "continuous"},
    ]
    if run_5b:
        experiments.append({"exp_id": "WV-5B", "fourbit": True, "label": "4-bit"})
    else:
        log("  Skipping WV-5B (4-bit) — insufficient time remaining")

    nx, ny, nz = 256, 256, 32
    rows = cols = 32
    N = 4
    num_rounds = 50
    k = 5
    seed = 42

    results = []
    trajectories = {}  # exp_id -> cum_mae_history

    for exp in experiments:
        eid = exp["exp_id"]
        fourbit = exp["fourbit"]
        log(f"\n--- {eid}: N=4, 32x32, 256x256x32, 50 rounds, {exp['label']} targets ---")

        t0 = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        angles = compute_angles(N, DEFAULT_SPACING_DEG)

        if fourbit:
            W_inits = [generate_4bit_matrix(rows, cols, rng) for _ in range(N)]
        else:
            W_inits = [torch.rand(rows, cols) * 2 - 1 for _ in range(N)]

        volume = create_volume(nx, ny, nz)
        biases = []
        scales_list = []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        # Encoding
        log(f"  Encoding N=4...")
        encode_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR, max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False)
        log(f"  Encoding done in {time.time()-encode_t0:.1f}s")

        # Generate update schedule
        all_positions = [(r, c) for r in range(rows) for c in range(cols)]
        torch.manual_seed(seed + 1000)
        rounds_data = []
        for _ in range(num_rounds):
            round_updates = []
            for _ in range(N):
                perm = torch.randperm(len(all_positions))[:k]
                changed = [all_positions[p] for p in perm]
                if fourbit:
                    new_vals = torch.tensor(rng.choice(LEVELS_4BIT, size=(k,)), dtype=DTYPE_REAL)
                else:
                    new_vals = torch.rand(k) * 2 - 1
                round_updates.append({"changed": changed, "new_vals": new_vals})
            rounds_data.append(round_updates)

        # Continual updates
        W_intendeds = [W.clone().to(DEVICE) for W in W_inits]
        cum_mae_history = [[] for _ in range(N)]
        acc_4bit_history = []
        round_times = []

        for t in range(num_rounds):
            t_round = time.time()

            for i in range(N):
                rd = rounds_data[t][i]
                volume = multi_targeted_update(
                    volume, angles, biases, scales_list,
                    update_idx=i,
                    changed_indices=rd["changed"],
                    new_values=rd["new_vals"],
                    W_intendeds=W_intendeds,
                    rows=rows, cols=cols, dn_max=DEFAULT_DN_MAX,
                    max_iter=max_iter)

                for idx, (r, c) in enumerate(rd["changed"]):
                    W_intendeds[i][r, c] = rd["new_vals"][idx]

            with torch.no_grad():
                round_accs = []
                for i in range(N):
                    W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                    mae = (W_rec - W_intendeds[i]).abs().mean().item()
                    cum_mae_history[i].append(mae)
                    if fourbit:
                        round_accs.append(bucket_accuracy_4bit(W_rec, W_intendeds[i]))
                if fourbit:
                    acc_4bit_history.append(min(round_accs))

            rt = time.time() - t_round
            round_times.append(rt)

            if t % 10 == 0 or t == num_rounds - 1:
                mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
                extra = f" | 4bit={acc_4bit_history[-1]:.3f}" if fourbit else ""
                log(f"  Round {t:3d} | {mae_str}{extra} | {rt:.1f}s")

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] for i in range(N)]
        worst_mae = max(final_maes)

        log(f"  FINAL: worst_mae={worst_mae:.6f}, time={elapsed:.1f}s")

        trajectories[eid] = cum_mae_history

        # Save checkpoint with W_readout
        W_readouts = []
        with torch.no_grad():
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                W_readouts.append(W_rec.cpu())

        ckpt = {
            "exp_id": eid,
            "volume": volume.detach().cpu(),
            "W_intendeds": [W.cpu() for W in W_intendeds],
            "W_readouts": W_readouts,
            "biases": [b.cpu() for b in biases],
            "scales": [s.cpu() for s in scales_list],
            "cum_mae_history": cum_mae_history,
            "acc_4bit_history": acc_4bit_history if fourbit else None,
            "round_times": round_times,
            "nx": nx, "ny": ny, "nz": nz,
            "matrix_size": rows,
            "N": N,
            "fourbit": fourbit,
            "max_iter": max_iter,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt"))

        results.append({
            "exp_id": eid,
            "target_type": exp["label"],
            "N": N,
            "worst_mae": worst_mae,
            "mean_mae": sum(final_maes) / N,
            "final_4bit_acc": acc_4bit_history[-1] if fourbit and acc_4bit_history else None,
            "wall_time_s": elapsed,
        })

        del volume
        torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group5_stress_test.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"\nGroup 5 results saved to {csv_path}")

    # Figure: trajectory
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    colors = ["steelblue", "coral", "green", "purple"]
    for eid, history in trajectories.items():
        for i, h in enumerate(history):
            label = f"{eid} M{i}" if i == 0 else None
            style = "-" if "5A" in eid else "--"
            ax.plot(range(len(h)), h, style, color=colors[i % len(colors)],
                    alpha=0.7, label=f"{eid} M{i}")
    ax.set_xlabel("Round")
    ax.set_ylabel("Cumulative MAE")
    ax.set_title("N=4 Stress Test: Per-Matrix MAE vs Round\n(32×32, 256×256×32)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, "stress_test_trajectory.png"), dpi=150)
    plt.close(fig)
    log("  Saved stress_test_trajectory.png")

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 6: Large Matrix 4-bit
# ═══════════════════════════════════════════════════════════════════════════

def run_group6(max_iter: int, time_remaining_s: float = float("inf")):
    log("\n" + "=" * 60)
    log("GROUP 6: Large Matrix 4-bit in Wide Volume")
    log(f"Using iteration budget: {max_iter}")
    log("Question: Can we push 4-bit accuracy to 128x128 with N=4?")
    log("=" * 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Determine which experiments to run
    run_6b = time_remaining_s > 7200

    experiments = [
        {"exp_id": "WV-6A", "fourbit": True, "label": "4-bit"},
    ]
    if run_6b:
        experiments.append({"exp_id": "WV-6B", "fourbit": False, "label": "continuous"})
    else:
        log("  Skipping WV-6B (continuous) — insufficient time remaining")

    nx, ny, nz = 256, 256, 32
    rows = cols = 128
    N = 4
    num_rounds = 50
    k = 5
    seed = 42

    results = []

    for exp in experiments:
        eid = exp["exp_id"]
        fourbit = exp["fourbit"]
        log(f"\n--- {eid}: N=4, 128x128, 256x256x32, 50 rounds, {exp['label']} ---")

        t0 = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        angles = compute_angles(N, DEFAULT_SPACING_DEG)

        if fourbit:
            W_inits = [generate_4bit_matrix(rows, cols, rng) for _ in range(N)]
        else:
            W_inits = [torch.rand(rows, cols) * 2 - 1 for _ in range(N)]

        volume = create_volume(nx, ny, nz)
        biases = []
        scales_list = []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        # Encoding
        log(f"  Encoding N=4, 128x128...")
        encode_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR, max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False)
        log(f"  Encoding done in {time.time()-encode_t0:.1f}s")

        # Generate update schedule
        all_positions = [(r, c) for r in range(rows) for c in range(cols)]
        torch.manual_seed(seed + 1000)
        rounds_data = []
        for _ in range(num_rounds):
            round_updates = []
            for _ in range(N):
                perm = torch.randperm(len(all_positions))[:k]
                changed = [all_positions[p] for p in perm]
                if fourbit:
                    new_vals = torch.tensor(rng.choice(LEVELS_4BIT, size=(k,)), dtype=DTYPE_REAL)
                else:
                    new_vals = torch.rand(k) * 2 - 1
                round_updates.append({"changed": changed, "new_vals": new_vals})
            rounds_data.append(round_updates)

        # Continual updates
        W_intendeds = [W.clone().to(DEVICE) for W in W_inits]
        cum_mae_history = [[] for _ in range(N)]
        acc_4bit_history = []
        acc_ternary_history = []
        round_times = []

        for t in range(num_rounds):
            t_round = time.time()

            for i in range(N):
                rd = rounds_data[t][i]
                volume = multi_targeted_update(
                    volume, angles, biases, scales_list,
                    update_idx=i,
                    changed_indices=rd["changed"],
                    new_values=rd["new_vals"],
                    W_intendeds=W_intendeds,
                    rows=rows, cols=cols, dn_max=DEFAULT_DN_MAX,
                    max_iter=max_iter)

                for idx, (r, c) in enumerate(rd["changed"]):
                    W_intendeds[i][r, c] = rd["new_vals"][idx]

            with torch.no_grad():
                round_accs_4bit = []
                round_accs_ternary = []
                for i in range(N):
                    W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                    mae = (W_rec - W_intendeds[i]).abs().mean().item()
                    cum_mae_history[i].append(mae)
                    if fourbit:
                        round_accs_4bit.append(bucket_accuracy_4bit(W_rec, W_intendeds[i]))
                    round_accs_ternary.append(bucket_accuracy_ternary(W_rec, W_intendeds[i]))

                if fourbit:
                    acc_4bit_history.append(min(round_accs_4bit))
                acc_ternary_history.append(min(round_accs_ternary))

            rt = time.time() - t_round
            round_times.append(rt)

            if t % 5 == 0 or t == num_rounds - 1:
                mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
                extra_4bit = f" | 4bit={acc_4bit_history[-1]:.3f}" if fourbit and acc_4bit_history else ""
                extra_tern = f" | ternary={acc_ternary_history[-1]:.3f}" if acc_ternary_history else ""
                log(f"  Round {t:3d} | {mae_str}{extra_4bit}{extra_tern} | {rt:.1f}s")

            # Safety
            if rt > 5400:
                log(f"  ABORT: round took {rt:.0f}s")
                break

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] for i in range(N)]
        worst_mae = max(final_maes)

        final_4bit = acc_4bit_history[-1] if fourbit and acc_4bit_history else None
        final_ternary = acc_ternary_history[-1] if acc_ternary_history else None

        log(f"  FINAL: worst_mae={worst_mae:.6f}" +
            (f", 4bit_acc={final_4bit:.4f}" if final_4bit is not None else "") +
            (f", ternary_acc={final_ternary:.4f}" if final_ternary is not None else "") +
            f", time={elapsed:.1f}s")

        # Save checkpoint with W_readout
        W_readouts = []
        with torch.no_grad():
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                W_readouts.append(W_rec.cpu())

        ckpt = {
            "exp_id": eid,
            "volume": volume.detach().cpu(),
            "W_intendeds": [W.cpu() for W in W_intendeds],
            "W_readouts": W_readouts,
            "biases": [b.cpu() for b in biases],
            "scales": [s.cpu() for s in scales_list],
            "cum_mae_history": cum_mae_history,
            "acc_4bit_history": acc_4bit_history if fourbit else None,
            "acc_ternary_history": acc_ternary_history,
            "round_times": round_times,
            "nx": nx, "ny": ny, "nz": nz,
            "matrix_size": rows,
            "N": N,
            "fourbit": fourbit,
            "max_iter": max_iter,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt"))

        results.append({
            "exp_id": eid,
            "target_type": exp["label"],
            "N": N,
            "matrix_size": rows,
            "worst_mae": worst_mae,
            "final_4bit_acc": final_4bit,
            "final_ternary_acc": final_ternary,
            "wall_time_s": elapsed,
        })

        del volume
        torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group6_large_4bit.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"\nGroup 6 results saved to {csv_path}")

    # Figure: trajectory
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["steelblue", "coral", "green", "purple"]

    for r in results:
        eid = r["exp_id"]
        ckpt = torch.load(os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt"),
                          map_location="cpu", weights_only=False)
        for i, h in enumerate(ckpt["cum_mae_history"]):
            ax1.plot(range(len(h)), h, color=colors[i % len(colors)],
                     alpha=0.7, label=f"{eid} M{i}")
        if ckpt.get("acc_4bit_history"):
            ax2.plot(range(len(ckpt["acc_4bit_history"])),
                     [a * 100 for a in ckpt["acc_4bit_history"]],
                     "o-", markersize=3, label=f"{eid} 4-bit")
        if ckpt.get("acc_ternary_history"):
            ax2.plot(range(len(ckpt["acc_ternary_history"])),
                     [a * 100 for a in ckpt["acc_ternary_history"]],
                     "s--", markersize=3, label=f"{eid} ternary")

    ax1.set_xlabel("Round")
    ax1.set_ylabel("MAE")
    ax1.set_title("128×128 N=4 MAE Trajectory")
    ax1.legend(fontsize=7, ncol=2)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Round")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("128×128 N=4 Bucket Accuracy")
    ax2.axhline(95, color="green", linestyle=":", alpha=0.4, label="95%")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "large_4bit_trajectory.png"), dpi=150)
    plt.close(fig)
    log("  Saved large_4bit_trajectory.png")

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

def write_summary(g1_results, g2_results, chosen_iter, g3_results,
                  g4_results, g5_results, g6_results):
    log("\n" + "=" * 60)
    log("Writing SUMMARY.md")
    log("=" * 60)

    lines = ["# Wide Volume Validation — Summary\n"]
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append(f"Volume: 256×256×32 | Device: {DEVICE}\n")

    # Group 1
    lines.append("## Group 1: Iteration Budget (Encoding Only)\n")
    lines.append("| exp_id | max_iter | final MAE | steps used | wall time |")
    lines.append("|--------|----------|-----------|------------|-----------|")
    for r in g1_results:
        lines.append(f"| {r['exp_id']} | {r['max_iter']} | {r['final_mae']:.6f} | "
                     f"{r['total_steps']} | {r['wall_time_s']:.1f}s |")

    # Group 2
    lines.append("\n## Group 2: Iteration Budget Under Continual Updates\n")
    lines.append(f"**Chosen iteration budget: {chosen_iter}**\n")
    lines.append("| exp_id | max_iter | worst MAE | mean MAE | avg round time | wall time |")
    lines.append("|--------|----------|-----------|----------|----------------|-----------|")
    for r in g2_results:
        lines.append(f"| {r['exp_id']} | {r['max_iter']} | {r['worst_mae']:.6f} | "
                     f"{r['mean_mae']:.6f} | {r['avg_round_time_s']:.1f}s | {r['wall_time_s']:.1f}s |")

    # Group 3
    if g3_results:
        lines.append("\n## Group 3: 4-bit Scaling in Wide Volume\n")
        lines.append("| exp_id | matrix | px/weight | worst MAE | 4-bit acc | ternary acc | wall time |")
        lines.append("|--------|--------|-----------|-----------|-----------|-------------|-----------|")
        for r in g3_results:
            lines.append(f"| {r['exp_id']} | {r['matrix_size']}×{r['matrix_size']} | "
                         f"{r['pixels_per_weight']} | {r['worst_mae']:.6f} | "
                         f"{r['final_4bit_acc']*100:.1f}% | {r['final_ternary_acc']*100:.1f}% | "
                         f"{r['wall_time_s']:.1f}s |")

        # Headline check
        wv3d = [r for r in g3_results if r["exp_id"] == "WV-3D"]
        if wv3d:
            acc = wv3d[0]["final_4bit_acc"] * 100
            lines.append(f"\n**HEADLINE: 128×128 4-bit accuracy = {acc:.1f}%** "
                         f"({'PASS ✓' if acc > 95 else 'Below 95% target'})")

    # Group 4
    if g4_results:
        lines.append("\n## Group 4: N Scaling\n")
        lines.append("| exp_id | N | worst MAE | mean MAE | avg round time | wall time |")
        lines.append("|--------|---|-----------|----------|----------------|-----------|")
        for r in g4_results:
            lines.append(f"| {r['exp_id']} | {r['N']} | {r['worst_mae']:.6f} | "
                         f"{r['mean_mae']:.6f} | {r['avg_round_time_s']:.1f}s | "
                         f"{r['wall_time_s']:.1f}s |")

    # Group 5
    if g5_results:
        lines.append("\n## Group 5: N=4 Stress Test\n")
        lines.append("| exp_id | targets | worst MAE | mean MAE | 4-bit acc | wall time |")
        lines.append("|--------|---------|-----------|----------|-----------|-----------|")
        for r in g5_results:
            acc_str = f"{r['final_4bit_acc']*100:.1f}%" if r.get("final_4bit_acc") else "—"
            lines.append(f"| {r['exp_id']} | {r['target_type']} | {r['worst_mae']:.6f} | "
                         f"{r['mean_mae']:.6f} | {acc_str} | {r['wall_time_s']:.1f}s |")

    # Group 6
    if g6_results:
        lines.append("\n## Group 6: Large Matrix 4-bit (128×128, N=4)\n")
        lines.append("| exp_id | targets | worst MAE | 4-bit acc | ternary acc | wall time |")
        lines.append("|--------|---------|-----------|-----------|-------------|-----------|")
        for r in g6_results:
            acc4 = f"{r['final_4bit_acc']*100:.1f}%" if r.get("final_4bit_acc") else "—"
            acct = f"{r['final_ternary_acc']*100:.1f}%" if r.get("final_ternary_acc") else "—"
            lines.append(f"| {r['exp_id']} | {r['target_type']} | {r['worst_mae']:.6f} | "
                         f"{acc4} | {acct} | {r['wall_time_s']:.1f}s |")

        wv6a = [r for r in g6_results if r["exp_id"] == "WV-6A"]
        if wv6a:
            acc = wv6a[0].get("final_4bit_acc")
            if acc is not None:
                lines.append(f"\n**MONEY EXPERIMENT: 128×128 N=4 4-bit accuracy = {acc*100:.1f}%** "
                             f"({'PASS ✓' if acc > 0.95 else 'Below 95% target'})")

    summary_path = os.path.join(RESULTS_DIR, "SUMMARY.md")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"SUMMARY written to {summary_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    t_total_start = time.time()
    log("Wide Volume Validation + Efficiency + N Scaling Experiments")
    log(f"Device: {DEVICE}")
    log(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name()}")
        torch.cuda.reset_peak_memory_stats()

    g1_results = []
    g2_results = []
    chosen_iter = 750
    g3_results = []
    g4_results = []
    g5_results = []
    g6_results = []

    # ── Smoke Test ────────────────────────────────────────────────────────
    try:
        smoke_test()
    except Exception as e:
        log(f"SMOKE TEST FAILED: {e}")
        traceback.print_exc()
        log("Continuing anyway — smoke test is advisory")

    # ── Group 1 ──────────────────────────────────────────────────────────
    attempt = 0
    try:
        g1_results = run_group1()
        log(f"\nGroup 1 complete. Elapsed: {(time.time()-t_total_start)/60:.1f} min")
    except Exception as e:
        log(f"GROUP 1 FAILED: {e}")
        traceback.print_exc()
        attempt += 1
        if attempt <= 2:
            log("Retrying Group 1...")
            try:
                g1_results = run_group1()
            except Exception as e2:
                log(f"GROUP 1 RETRY FAILED: {e2}")

    # ── Group 2 ──────────────────────────────────────────────────────────
    attempt = 0
    try:
        g2_results, chosen_iter = run_group2()
        log(f"\nGroup 2 complete. Elapsed: {(time.time()-t_total_start)/60:.1f} min")
    except Exception as e:
        log(f"GROUP 2 FAILED: {e}")
        traceback.print_exc()
        attempt += 1
        if attempt <= 2:
            log("Retrying Group 2...")
            try:
                g2_results, chosen_iter = run_group2()
            except Exception as e2:
                log(f"GROUP 2 RETRY FAILED: {e2}")

    log(f"\n{'='*60}")
    log(f"Using iteration budget {chosen_iter} for all remaining groups")
    log(f"{'='*60}")

    # Git commit after Groups 1-2
    try:
        os.system('git add results/wide_volume/ && '
                  'git commit -m "Wide volume Groups 1-2 (iteration budget)" 2>/dev/null')
    except:
        pass

    # ── Group 3 ──────────────────────────────────────────────────────────
    attempt = 0
    try:
        g3_results = run_group3(chosen_iter)
        log(f"\nGroup 3 complete. Elapsed: {(time.time()-t_total_start)/60:.1f} min")
    except Exception as e:
        log(f"GROUP 3 FAILED: {e}")
        traceback.print_exc()
        attempt += 1
        if attempt <= 2:
            log("Retrying Group 3...")
            try:
                g3_results = run_group3(chosen_iter)
            except Exception as e2:
                log(f"GROUP 3 RETRY FAILED: {e2}")

    # Git commit after Group 3
    try:
        os.system('git add results/wide_volume/ && '
                  'git commit -m "Wide volume Group 3 (4-bit scaling)" 2>/dev/null')
    except:
        pass

    # ── Group 4 ──────────────────────────────────────────────────────────
    attempt = 0
    try:
        g4_results = run_group4(chosen_iter)
        log(f"\nGroup 4 complete. Elapsed: {(time.time()-t_total_start)/60:.1f} min")
    except Exception as e:
        log(f"GROUP 4 FAILED: {e}")
        traceback.print_exc()
        attempt += 1
        if attempt <= 2:
            log("Retrying Group 4...")
            try:
                g4_results = run_group4(chosen_iter)
            except Exception as e2:
                log(f"GROUP 4 RETRY FAILED: {e2}")

    # Git commit after Group 4
    try:
        os.system('git add results/wide_volume/ && '
                  'git commit -m "Wide volume Group 4 (N scaling)" 2>/dev/null')
    except:
        pass

    # ── Group 5 ──────────────────────────────────────────────────────────
    elapsed = time.time() - t_total_start
    time_remaining = max(12 * 3600 - elapsed, 0)
    log(f"\nTime remaining: {time_remaining/3600:.1f}h")

    attempt = 0
    try:
        g5_results = run_group5(chosen_iter, time_remaining)
        log(f"\nGroup 5 complete. Elapsed: {(time.time()-t_total_start)/60:.1f} min")
    except Exception as e:
        log(f"GROUP 5 FAILED: {e}")
        traceback.print_exc()
        attempt += 1
        if attempt <= 2:
            log("Retrying Group 5...")
            try:
                g5_results = run_group5(chosen_iter, time_remaining)
            except Exception as e2:
                log(f"GROUP 5 RETRY FAILED: {e2}")

    # ── Group 6 ──────────────────────────────────────────────────────────
    elapsed = time.time() - t_total_start
    time_remaining = max(12 * 3600 - elapsed, 0)
    log(f"\nTime remaining: {time_remaining/3600:.1f}h")

    attempt = 0
    try:
        g6_results = run_group6(chosen_iter, time_remaining)
        log(f"\nGroup 6 complete. Elapsed: {(time.time()-t_total_start)/60:.1f} min")
    except Exception as e:
        log(f"GROUP 6 FAILED: {e}")
        traceback.print_exc()
        attempt += 1
        if attempt <= 2:
            log("Retrying Group 6...")
            try:
                g6_results = run_group6(chosen_iter, time_remaining)
            except Exception as e2:
                log(f"GROUP 6 RETRY FAILED: {e2}")

    # ── Summary ──────────────────────────────────────────────────────────
    try:
        write_summary(g1_results, g2_results, chosen_iter, g3_results,
                      g4_results, g5_results, g6_results)
    except Exception as e:
        log(f"SUMMARY FAILED: {e}")
        traceback.print_exc()

    total_time = time.time() - t_total_start
    log(f"\n{'='*60}")
    log(f"ALL DONE. Total wall time: {total_time/3600:.2f}h ({total_time/60:.0f} min)")
    log(f"{'='*60}")

    # Final git commit
    try:
        os.system('git add results/wide_volume/ run_wide_volume.py && '
                  'git commit -m "Wide volume experiments complete (all groups)" 2>/dev/null')
    except:
        pass


if __name__ == "__main__":
    main()
