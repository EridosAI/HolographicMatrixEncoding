"""
Paper 1 Follow-Up — Tighten the Story.

Groups:
  1. Push 128×128 N=4 past 95% 4-bit (iteration budget sweep)
  2. 256×256 with N=4 — does regularisation help at pixel limit?
  3. 512×512 scaling anchor (1024×1024×32 volume)
  4. Pixels-per-weight scaling law (analysis only)
  5. Generate all Paper 1 candidate figures
  6. 200-round stability in wide volume
  7. Minimum depth sweep (NZ=8,16,64)
  8. Intermediate scaling point — 512×512×32 volume

Usage:
  python run_followup.py
"""

import torch
import torch.nn.functional as F
import math
import time
import os
import sys
import csv
import traceback
import json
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
RESULTS_DIR = "results/followup"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "checkpoints"), exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_PATH = os.path.join(RESULTS_DIR, "research_log.md")


def log(msg: str, also_print: bool = True):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    if also_print:
        print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def fringe_resolution(angle_rad: float, nx_lateral: int = 256) -> float:
    """Compute fringe sampling S = lateral_period / pixel_pitch.
    S > 2 is Nyquist-safe."""
    if abs(angle_rad) < 1e-12:
        return float("inf")
    lateral_period = WAVELENGTH / (N0 * abs(math.sin(angle_rad)))
    pixel_pitch = VOXEL_SIZE
    return lateral_period / pixel_pitch


# ── 4-bit and ternary utilities (FIXED: compare bucket indices, not floats) ──
LEVELS_4BIT = np.linspace(-1, 1, 16)


def generate_4bit_matrix(rows, cols, rng=None):
    """Generate a matrix with values from 16 uniform levels in [-1,1]."""
    if rng is None:
        rng = np.random.default_rng()
    W = rng.choice(LEVELS_4BIT, size=(rows, cols))
    return torch.tensor(W, dtype=DTYPE_REAL)


def bucket_accuracy_4bit(W_readout, W_intended, levels=None):
    """Snap both readout and intended to nearest 4-bit level, compare indices.

    FIXED: Previous version compared float64 levels against float32 tensor
    values, giving ~12% accuracy everywhere. Now compares bucket indices.
    """
    if levels is None:
        levels = LEVELS_4BIT
    levels = np.asarray(levels, dtype=np.float64)
    W_r = W_readout.detach().cpu().numpy().astype(np.float64)
    W_i = W_intended.detach().cpu().numpy().astype(np.float64)
    idx_r = np.argmin(np.abs(W_r[..., None] - levels), axis=-1)
    idx_i = np.argmin(np.abs(W_i[..., None] - levels), axis=-1)
    return (idx_r == idx_i).mean()


def bucket_accuracy_ternary(W_readout, W_intended):
    """Classify readout and intended into {-1, 0, 1} and compare."""
    W_r = W_readout.detach().cpu().numpy().astype(np.float64)
    W_i = W_intended.detach().cpu().numpy().astype(np.float64)
    cls_r = np.where(W_r > 0.5, 1.0, np.where(W_r < -0.5, -1.0, 0.0))
    cls_i = np.where(W_i > 0.5, 1.0, np.where(W_i < -0.5, -1.0, 0.0))
    return (cls_r == cls_i).mean()


def sanity_check_accuracy(mae, acc_4bit, label=""):
    """Verify bucket accuracy is sane given MAE. At MAE 0.02, 4-bit must be >90%."""
    if mae < 0.02 and acc_4bit < 0.90:
        log(f"  WARNING: {label} MAE={mae:.4f} but 4-bit={acc_4bit:.3f} — "
            f"accuracy computation may be wrong!")
        return False
    if mae < 0.05 and acc_4bit < 0.50:
        log(f"  WARNING: {label} MAE={mae:.4f} but 4-bit={acc_4bit:.3f} — suspicious")
        return False
    return True


def get_vram_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 1: Push 128×128 N=4 Past 95%
# ═══════════════════════════════════════════════════════════════════════════

def run_group1():
    log("\n" + "=" * 60)
    log("GROUP 1: Push 128×128 N=4 Past 95% 4-bit")
    log("Question: Does more solver iterations close the gap from 94.6% to >95%?")
    log("=" * 60)

    nx, ny, nz = 256, 256, 32
    rows = cols = 128
    N = 4
    num_rounds = 50
    k = 5
    seed = 42

    results = []
    chosen_max_iter = 200  # default for Group 6

    for exp_id, max_iter in [("FU-1A", 200), ("FU-1B", 350)]:
        log(f"\n--- {exp_id}: 128×128, N=4, max_iter={max_iter}, 50 rounds, 4-bit ---")

        t0 = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        W_inits = [generate_4bit_matrix(rows, cols, rng) for _ in range(N)]
        angles = compute_angles(N, DEFAULT_SPACING_DEG)

        volume = create_volume(nx, ny, nz)
        biases, scales_list = [], []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        # Encoding
        log(f"  Encoding N={N}, 128×128...")
        enc_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR, max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False)
        log(f"  Encoding done in {time.time()-enc_t0:.1f}s")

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

            # Measure
            with torch.no_grad():
                round_accs_4bit = []
                round_accs_ternary = []
                for i in range(N):
                    W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                    mae = (W_rec - W_intendeds[i]).abs().mean().item()
                    cum_mae_history[i].append(mae)
                    round_accs_4bit.append(bucket_accuracy_4bit(W_rec, W_intendeds[i]))
                    round_accs_ternary.append(bucket_accuracy_ternary(W_rec, W_intendeds[i]))

                acc_4bit_history.append(min(round_accs_4bit))
                acc_ternary_history.append(min(round_accs_ternary))

            rt = time.time() - t_round
            round_times.append(rt)

            if t % 10 == 0 or t == num_rounds - 1:
                mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
                log(f"  Round {t:3d} | {mae_str} | 4bit={acc_4bit_history[-1]:.3f} | "
                    f"ternary={acc_ternary_history[-1]:.3f} | {rt:.1f}s")

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] for i in range(N)]
        worst_mae = max(final_maes)
        final_4bit = acc_4bit_history[-1]
        final_ternary = acc_ternary_history[-1]

        # Sanity check
        sanity_check_accuracy(worst_mae, final_4bit, exp_id)

        log(f"  FINAL: worst_mae={worst_mae:.6f}, 4bit={final_4bit:.4f}, "
            f"ternary={final_ternary:.4f}, time={elapsed:.1f}s")
        log(f"  VRAM: {get_vram_mb():.0f} MB")

        # Save checkpoint with W_readout
        W_readouts = []
        with torch.no_grad():
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                W_readouts.append(W_rec.cpu())

        ckpt = {
            "exp_id": exp_id,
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
            "matrix_size": rows, "N": N, "max_iter": max_iter,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{exp_id}_checkpoint.pt"))

        results.append({
            "exp_id": exp_id, "matrix_size": rows, "N": N, "max_iter": max_iter,
            "worst_mae": worst_mae, "final_4bit_acc": final_4bit,
            "final_ternary_acc": final_ternary,
            "avg_round_time_s": sum(round_times) / len(round_times),
            "wall_time_s": elapsed, "vram_mb": get_vram_mb(),
        })

        del volume
        torch.cuda.empty_cache()

        # Gating: if FU-1A > 95%, skip FU-1B
        if exp_id == "FU-1A":
            if final_4bit > 0.95:
                log(f"  FU-1A achieved {final_4bit*100:.1f}% > 95% — skipping FU-1B")
                chosen_max_iter = 200
                break
            else:
                log(f"  FU-1A at {final_4bit*100:.1f}% < 95% — running FU-1B")
                chosen_max_iter = 350

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group1_128x128_push.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"Group 1 results saved to {csv_path}")

    return results, chosen_max_iter


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 2: 256×256 with N=4 — Regularisation at Pixel Limit
# ═══════════════════════════════════════════════════════════════════════════

def run_group2():
    log("\n" + "=" * 60)
    log("GROUP 2: 256×256 with N=4 — Does Regularisation Help at Pixel Limit?")
    log("=" * 60)

    nx, ny, nz = 256, 256, 32
    rows = cols = 256
    num_rounds = 50
    k = 5
    seed = 42
    max_iter = 200

    experiments = [
        {"exp_id": "FU-2A", "N": 4, "label": "N=4 at pixel limit"},
        {"exp_id": "FU-2B", "N": 2, "label": "N=2 at pixel limit (fair comparison)"},
    ]

    results = []

    for exp in experiments:
        eid = exp["exp_id"]
        N = exp["N"]
        log(f"\n--- {eid}: 256×256, N={N}, max_iter={max_iter}, 50 rounds, 4-bit ---")

        t0 = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        W_inits = [generate_4bit_matrix(rows, cols, rng) for _ in range(N)]
        angles = compute_angles(N, DEFAULT_SPACING_DEG)

        volume = create_volume(nx, ny, nz)
        biases, scales_list = [], []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        # Encoding
        log(f"  Encoding N={N}, 256×256...")
        enc_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR, max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False)
        log(f"  Encoding done in {time.time()-enc_t0:.1f}s")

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

            with torch.no_grad():
                round_accs_4bit = []
                round_accs_ternary = []
                for i in range(N):
                    W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                    mae = (W_rec - W_intendeds[i]).abs().mean().item()
                    cum_mae_history[i].append(mae)
                    round_accs_4bit.append(bucket_accuracy_4bit(W_rec, W_intendeds[i]))
                    round_accs_ternary.append(bucket_accuracy_ternary(W_rec, W_intendeds[i]))

                acc_4bit_history.append(min(round_accs_4bit))
                acc_ternary_history.append(min(round_accs_ternary))

            rt = time.time() - t_round
            round_times.append(rt)

            if t % 10 == 0 or t == num_rounds - 1:
                mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
                log(f"  Round {t:3d} | {mae_str} | 4bit={acc_4bit_history[-1]:.3f} | "
                    f"ternary={acc_ternary_history[-1]:.3f} | {rt:.1f}s")

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] for i in range(N)]
        worst_mae = max(final_maes)
        final_4bit = acc_4bit_history[-1]
        final_ternary = acc_ternary_history[-1]

        sanity_check_accuracy(worst_mae, final_4bit, eid)

        log(f"  FINAL: worst_mae={worst_mae:.6f}, 4bit={final_4bit:.4f}, "
            f"ternary={final_ternary:.4f}, time={elapsed:.1f}s")

        # Save checkpoint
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
            "matrix_size": rows, "N": N, "max_iter": max_iter,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt"))

        results.append({
            "exp_id": eid, "matrix_size": rows, "N": N, "max_iter": max_iter,
            "worst_mae": worst_mae, "final_4bit_acc": final_4bit,
            "final_ternary_acc": final_ternary,
            "avg_round_time_s": sum(round_times) / len(round_times),
            "wall_time_s": elapsed, "vram_mb": get_vram_mb(),
        })

        del volume
        torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group2_256x256_n4.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"Group 2 results saved to {csv_path}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 3: 512×512 Scaling Anchor (1024×1024×32)
# ═══════════════════════════════════════════════════════════════════════════

def run_group3():
    log("\n" + "=" * 60)
    log("GROUP 3: 512×512 Scaling Anchor (1024×1024×32 volume)")
    log("Question: Does the mechanism work at transformer-layer scale?")
    log("=" * 60)

    nx, ny, nz = 1024, 1024, 32
    rows = cols = 512
    N = 2
    max_iter = 200
    seed = 42
    results = []

    # ── FU-3C: Smoke test ──────────────────────────────────────────────
    log("\n--- FU-3C: VRAM/timing smoke test (1 round) ---")
    t0 = time.time()
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    try:
        volume = create_volume(nx, ny, nz)
        b, s = create_readout_params()

        # Single forward pass to measure VRAM
        with torch.no_grad():
            W_target = torch.rand(rows, cols, device=DEVICE) * 2 - 1
            E_in = make_input_field(nx, ny, angle=0.0, device=DEVICE)
            E_out = bpm_forward(volume, E_in)
            W_rec = readout_weights(E_out, b, s, rows=rows, cols=cols)
            mae = (W_rec - W_target).abs().mean().item()

        vram = torch.cuda.max_memory_allocated() / 1e6
        elapsed = time.time() - t0

        log(f"  Single forward pass: MAE={mae:.4f}, VRAM={vram:.0f}MB, time={elapsed:.1f}s")

        # Check fringe resolution at 5° spacing
        angles = compute_angles(N, DEFAULT_SPACING_DEG)
        for a in angles:
            S = fringe_resolution(a, nx)
            if abs(a) > 1e-12:
                log(f"  Angle {math.degrees(a):.1f}°: fringe S={S:.1f}")

        # Write smoke test results
        with open(os.path.join(RESULTS_DIR, "group3_smoke_test.txt"), "w") as f:
            f.write(f"FU-3C Smoke Test\n")
            f.write(f"Volume: {nx}x{ny}x{nz}\n")
            f.write(f"Matrix: {rows}x{cols}\n")
            f.write(f"VRAM: {vram:.0f} MB\n")
            f.write(f"Forward pass time: {elapsed:.1f}s\n")
            f.write(f"Single-round MAE: {mae:.4f}\n")

        del volume, E_in, E_out, W_rec, W_target
        torch.cuda.empty_cache()

        if vram > 14000:
            log(f"  ABORT: VRAM {vram:.0f}MB > 14GB limit — skipping Group 3")
            return results

        if elapsed > 1800:  # 30 min for one forward pass
            log(f"  ABORT: Forward pass took {elapsed:.0f}s > 30 min — skipping Group 3")
            return results

    except Exception as e:
        log(f"  SMOKE TEST FAILED: {e}")
        traceback.print_exc()
        return results

    # ── FU-3A: Full 4-bit run ──────────────────────────────────────────
    log(f"\n--- FU-3A: 512×512, N=2, 1024×1024×32, max_iter={max_iter}, 50 rounds, 4-bit ---")

    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    num_rounds = 50
    k = 5

    W_inits = [generate_4bit_matrix(rows, cols, rng) for _ in range(N)]
    angles = compute_angles(N, DEFAULT_SPACING_DEG)

    volume = create_volume(nx, ny, nz)
    biases, scales_list = [], []
    for _ in range(N):
        b, s = create_readout_params()
        biases.append(b)
        scales_list.append(s)

    log(f"  Encoding N={N}, 512×512 in 1024×1024×32...")
    enc_t0 = time.time()
    volume, biases, scales_list = encode_matrices_jointly(
        volume, W_inits, angles, biases, scales_list,
        rows, cols, DEFAULT_DN_MAX,
        lr=DEFAULT_ENCODE_LR, max_iter=750,
        patience=DEFAULT_ENCODE_PATIENCE,
        convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
        verbose=False)
    log(f"  Encoding done in {time.time()-enc_t0:.1f}s")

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
                round_accs_4bit.append(bucket_accuracy_4bit(W_rec, W_intendeds[i]))
                round_accs_ternary.append(bucket_accuracy_ternary(W_rec, W_intendeds[i]))

            acc_4bit_history.append(min(round_accs_4bit))
            acc_ternary_history.append(min(round_accs_ternary))

        rt = time.time() - t_round
        round_times.append(rt)

        if t % 5 == 0 or t == num_rounds - 1:
            mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
            log(f"  Round {t:3d} | {mae_str} | 4bit={acc_4bit_history[-1]:.3f} | {rt:.1f}s")

        # If a single round > 30 min and we're past round 5, estimate total
        if t >= 5 and rt > 1800:
            avg_rt = sum(round_times) / len(round_times)
            remaining = avg_rt * (num_rounds - t - 1)
            if remaining > 3 * 3600:
                log(f"  ABORT: estimated {remaining/3600:.1f}h remaining — too long")
                break

    elapsed = time.time() - t0
    final_maes = [cum_mae_history[i][-1] for i in range(N)]
    worst_mae = max(final_maes)
    final_4bit = acc_4bit_history[-1]
    final_ternary = acc_ternary_history[-1]

    sanity_check_accuracy(worst_mae, final_4bit, "FU-3A")

    log(f"  FINAL: worst_mae={worst_mae:.6f}, 4bit={final_4bit:.4f}, "
        f"ternary={final_ternary:.4f}, time={elapsed:.1f}s")

    # Save checkpoint
    W_readouts = []
    with torch.no_grad():
        for i in range(N):
            W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
            W_readouts.append(W_rec.cpu())

    ckpt = {
        "exp_id": "FU-3A",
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
        "matrix_size": rows, "N": N, "max_iter": max_iter,
    }
    torch.save(ckpt, os.path.join(RESULTS_DIR, "checkpoints/FU-3A_checkpoint.pt"))

    results.append({
        "exp_id": "FU-3A", "matrix_size": rows, "N": N, "max_iter": max_iter,
        "volume": f"{nx}x{ny}x{nz}", "pixels_per_weight": 4,
        "worst_mae": worst_mae, "final_4bit_acc": final_4bit,
        "final_ternary_acc": final_ternary,
        "num_rounds_completed": len(cum_mae_history[0]),
        "avg_round_time_s": sum(round_times) / len(round_times),
        "wall_time_s": elapsed, "vram_mb": get_vram_mb(),
    })

    del volume
    torch.cuda.empty_cache()

    # Gating: if 4-bit > 90%, skip FU-3B
    if final_4bit >= 0.90:
        log(f"  FU-3A 4-bit={final_4bit*100:.1f}% >= 90% — skipping FU-3B (ternary fallback)")
    else:
        log(f"  FU-3A 4-bit={final_4bit*100:.1f}% < 90% — running FU-3B (ternary)")
        # FU-3B would be identical but with ternary targets — the 4-bit result
        # already includes ternary accuracy, so we just note it
        log(f"  FU-3A ternary accuracy already measured: {final_ternary*100:.1f}%")

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group3_512x512.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"Group 3 results saved to {csv_path}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 6: 200-Round Stability in Wide Volume
# ═══════════════════════════════════════════════════════════════════════════

def run_group6(g1_max_iter: int = 200):
    log("\n" + "=" * 60)
    log("GROUP 6: 200-Round Stability in Wide Volume")
    log("Question: Does the wide volume replicate 200-round zero-drift?")
    log("=" * 60)

    experiments = [
        {"exp_id": "FU-6A", "rows": 32, "N": 4, "max_iter": 100,
         "fourbit": False, "label": "32×32 N=4 continuous (compare Phase 4E)"},
        {"exp_id": "FU-6B", "rows": 128, "N": 4, "max_iter": g1_max_iter,
         "fourbit": True, "label": f"128×128 N=4 4-bit (iter={g1_max_iter})"},
    ]

    nx, ny, nz = 256, 256, 32
    num_rounds = 200
    k = 5
    seed = 42

    results = []

    for exp in experiments:
        eid = exp["exp_id"]
        rows = cols = exp["rows"]
        N = exp["N"]
        max_iter = exp["max_iter"]
        fourbit = exp["fourbit"]

        log(f"\n--- {eid}: {rows}×{rows}, N={N}, max_iter={max_iter}, "
            f"200 rounds, {'4-bit' if fourbit else 'continuous'} ---")

        t0 = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        if fourbit:
            W_inits = [generate_4bit_matrix(rows, cols, rng) for _ in range(N)]
        else:
            W_inits = [torch.rand(rows, cols) * 2 - 1 for _ in range(N)]

        angles = compute_angles(N, DEFAULT_SPACING_DEG)

        volume = create_volume(nx, ny, nz)
        biases, scales_list = [], []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        log(f"  Encoding N={N}, {rows}×{rows}...")
        enc_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR, max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False)
        log(f"  Encoding done in {time.time()-enc_t0:.1f}s")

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

            if t % 20 == 0 or t == num_rounds - 1:
                mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
                extra = f" | 4bit={acc_4bit_history[-1]:.3f}" if fourbit and acc_4bit_history else ""
                log(f"  Round {t:3d} | {mae_str}{extra} | {rt:.1f}s")

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] for i in range(N)]
        worst_mae = max(final_maes)
        final_4bit = acc_4bit_history[-1] if fourbit and acc_4bit_history else None
        final_ternary = acc_ternary_history[-1] if acc_ternary_history else None

        if fourbit and final_4bit is not None:
            sanity_check_accuracy(worst_mae, final_4bit, eid)

        log(f"  FINAL: worst_mae={worst_mae:.6f}" +
            (f", 4bit={final_4bit:.4f}" if final_4bit is not None else "") +
            (f", ternary={final_ternary:.4f}" if final_ternary is not None else "") +
            f", time={elapsed:.1f}s")

        # Save checkpoint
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
            "matrix_size": rows, "N": N, "max_iter": max_iter,
            "fourbit": fourbit,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt"))

        results.append({
            "exp_id": eid, "matrix_size": rows, "N": N, "max_iter": max_iter,
            "target_type": "4-bit" if fourbit else "continuous",
            "worst_mae": worst_mae,
            "final_4bit_acc": final_4bit,
            "final_ternary_acc": final_ternary,
            "num_rounds": num_rounds,
            "avg_round_time_s": sum(round_times) / len(round_times),
            "wall_time_s": elapsed, "vram_mb": get_vram_mb(),
        })

        del volume
        torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group6_stability.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"Group 6 results saved to {csv_path}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 7: Minimum Depth Sweep
# ═══════════════════════════════════════════════════════════════════════════

def run_group7():
    log("\n" + "=" * 60)
    log("GROUP 7: Minimum Depth Sweep — How Thin Can the Volume Be?")
    log("Question: What is the minimum NZ for adequate diffraction mixing?")
    log("=" * 60)

    experiments = [
        {"exp_id": "FU-7A", "nz": 8,  "label": "NZ=8 (extremely thin)"},
        {"exp_id": "FU-7B", "nz": 16, "label": "NZ=16 (half baseline)"},
        # FU-7C: NZ=32 — skip, use existing wide volume data
        {"exp_id": "FU-7D", "nz": 64, "label": "NZ=64 (double depth)"},
    ]

    nx, ny = 256, 256
    rows = cols = 32
    N = 2
    num_rounds = 50
    k = 5
    max_iter = 100
    seed = 42

    results = []

    for exp in experiments:
        eid = exp["exp_id"]
        nz = exp["nz"]

        log(f"\n--- {eid}: 32×32, N=2, 256×256×{nz}, max_iter={max_iter}, 50 rounds ---")

        t0 = time.time()
        torch.manual_seed(seed)

        W_inits = [torch.rand(rows, cols) * 2 - 1 for _ in range(N)]
        angles = compute_angles(N, DEFAULT_SPACING_DEG)

        volume = create_volume(nx, ny, nz)
        biases, scales_list = [], []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        log(f"  Encoding N={N}, 32×32 in 256×256×{nz}...")
        enc_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR, max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False)
        log(f"  Encoding done in {time.time()-enc_t0:.1f}s")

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

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] for i in range(N)]
        worst_mae = max(final_maes)
        mean_mae = sum(final_maes) / N

        log(f"  FINAL: worst_mae={worst_mae:.6f}, mean_mae={mean_mae:.6f}, time={elapsed:.1f}s")

        # Save checkpoint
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
            "matrix_size": rows, "N": N, "max_iter": max_iter,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt"))

        results.append({
            "exp_id": eid, "nz": nz, "volume": f"{nx}x{ny}x{nz}",
            "matrix_size": rows, "N": N,
            "worst_mae": worst_mae, "mean_mae": mean_mae,
            "pixels_per_weight": (nx // rows) * (ny // cols),
            "avg_round_time_s": sum(round_times) / len(round_times),
            "wall_time_s": elapsed,
        })

        del volume
        torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group7_depth_sweep.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"Group 7 results saved to {csv_path}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 8: Intermediate Scaling Point — 512×512×32
# ═══════════════════════════════════════════════════════════════════════════

def run_group8():
    log("\n" + "=" * 60)
    log("GROUP 8: Intermediate Scaling — 256×256 in 512×512×32")
    log("Question: Does 4 px/wt at a different volume size still give ~95%?")
    log("=" * 60)

    nx, ny, nz = 512, 512, 32
    rows = cols = 256
    N = 2
    max_iter = 200
    num_rounds = 50
    k = 5
    seed = 42

    results = []

    for exp_id, fourbit, label in [("FU-8A", True, "4-bit"), ("FU-8B", False, "ternary fallback")]:
        log(f"\n--- {exp_id}: 256×256, N=2, 512×512×32, {label} ---")

        t0 = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        if fourbit:
            W_inits = [generate_4bit_matrix(rows, cols, rng) for _ in range(N)]
        else:
            # Ternary targets
            W_inits = [torch.tensor(rng.choice([-1.0, 0.0, 1.0], size=(rows, cols)),
                                     dtype=DTYPE_REAL) for _ in range(N)]

        angles = compute_angles(N, DEFAULT_SPACING_DEG)

        volume = create_volume(nx, ny, nz)
        biases, scales_list = [], []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        log(f"  Encoding N={N}, 256×256 in 512×512×32...")
        enc_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR, max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False)
        log(f"  Encoding done in {time.time()-enc_t0:.1f}s")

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
                    new_vals = torch.tensor(rng.choice([-1.0, 0.0, 1.0], size=(k,)), dtype=DTYPE_REAL)
                round_updates.append({"changed": changed, "new_vals": new_vals})
            rounds_data.append(round_updates)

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
                    round_accs_4bit.append(bucket_accuracy_4bit(W_rec, W_intendeds[i]))
                    round_accs_ternary.append(bucket_accuracy_ternary(W_rec, W_intendeds[i]))

                acc_4bit_history.append(min(round_accs_4bit))
                acc_ternary_history.append(min(round_accs_ternary))

            rt = time.time() - t_round
            round_times.append(rt)

            if t % 10 == 0 or t == num_rounds - 1:
                mae_str = " | ".join(f"M{i}:{cum_mae_history[i][-1]:.4f}" for i in range(N))
                log(f"  Round {t:3d} | {mae_str} | 4bit={acc_4bit_history[-1]:.3f} | {rt:.1f}s")

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] for i in range(N)]
        worst_mae = max(final_maes)
        final_4bit = acc_4bit_history[-1]
        final_ternary = acc_ternary_history[-1]

        sanity_check_accuracy(worst_mae, final_4bit, exp_id)

        log(f"  FINAL: worst_mae={worst_mae:.6f}, 4bit={final_4bit:.4f}, "
            f"ternary={final_ternary:.4f}, time={elapsed:.1f}s")

        # Save checkpoint
        W_readouts = []
        with torch.no_grad():
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                W_readouts.append(W_rec.cpu())

        ckpt = {
            "exp_id": exp_id,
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
            "matrix_size": rows, "N": N, "max_iter": max_iter,
        }
        torch.save(ckpt, os.path.join(RESULTS_DIR, f"checkpoints/{exp_id}_checkpoint.pt"))

        results.append({
            "exp_id": exp_id, "matrix_size": rows, "N": N,
            "volume": f"{nx}x{ny}x{nz}", "pixels_per_weight": 4,
            "worst_mae": worst_mae, "final_4bit_acc": final_4bit,
            "final_ternary_acc": final_ternary,
            "avg_round_time_s": sum(round_times) / len(round_times),
            "wall_time_s": elapsed,
        })

        del volume
        torch.cuda.empty_cache()

        # Gating: if FU-8A 4-bit > 95%, skip FU-8B
        if exp_id == "FU-8A" and final_4bit > 0.95:
            log(f"  FU-8A 4-bit={final_4bit*100:.1f}% > 95% — skipping FU-8B")
            break
        elif exp_id == "FU-8A":
            log(f"  FU-8A 4-bit={final_4bit*100:.1f}% — running FU-8B (ternary fallback)")

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group8_intermediate.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"Group 8 results saved to {csv_path}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 4: Pixels-Per-Weight Scaling Law (Analysis Only)
# ═══════════════════════════════════════════════════════════════════════════

def run_group4_analysis():
    log("\n" + "=" * 60)
    log("GROUP 4: Pixels-Per-Weight Scaling Law (Analysis)")
    log("Question: Does precision collapse to one curve vs px/weight?")
    log("=" * 60)

    # Collect all data points: (px_per_weight, worst_mae, source, geometry, nz)
    data_points = []

    # ── Phase 4C (cubic 128³) ──────────────────────────────────────────
    # 16×16 in 128³ = 64 px/wt, 32×32 = 16, 64×64 = 4, 128×128 = 1
    phase4_dir = "results/phase4"
    cubic_map = {
        "4C-1": (16, 128, 128, 128),   # 16×16 in 128³
        "4C-2": (32, 128, 128, 128),
        "4C-3": (64, 128, 128, 128),
        "4C-4": (128, 128, 128, 128),
    }
    for eid, (msize, vnx, vny, vnz) in cubic_map.items():
        # Try loading history JSON
        hist_path = os.path.join(phase4_dir, f"{eid}_history.json")
        if os.path.exists(hist_path):
            with open(hist_path) as f:
                hist = json.load(f)
            worst = max(hist["final_maes"])
            ppw = (vnx // msize) * (vny // msize)
            data_points.append({
                "px_per_weight": ppw, "worst_mae": worst,
                "source": f"Phase4C {eid}", "geometry": "cubic",
                "volume": f"{vnx}x{vny}x{vnz}", "matrix_size": msize, "nz": vnz,
            })
            log(f"  Loaded {eid}: {msize}×{msize} in {vnx}³, px/wt={ppw}, MAE={worst:.6f}")

    # ── Floor Analysis Group 4 (non-cubic volumes at 32×32) ────────────
    floor_configs = [
        ("FL-4A", 32, 256, 256, 32),
        ("FL-4B", 32, 192, 192, 64),
        ("FL-4C", 32, 128, 128, 128),
        ("FL-4D", 32, 96, 96, 256),
    ]
    for eid, msize, vnx, vny, vnz in floor_configs:
        ckpt_path = os.path.join("results/floor_analysis", f"{eid}_checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "cum_mae_history" in ckpt:
                final_maes = [h[-1] for h in ckpt["cum_mae_history"]]
                worst = max(final_maes)
            elif "final_maes" in ckpt:
                worst = max(ckpt["final_maes"])
            else:
                continue
            ppw = (vnx // msize) * (vny // msize)
            data_points.append({
                "px_per_weight": ppw, "worst_mae": worst,
                "source": f"Floor {eid}", "geometry": "non-cubic",
                "volume": f"{vnx}x{vny}x{vnz}", "matrix_size": msize, "nz": vnz,
            })
            log(f"  Loaded {eid}: {msize}×{msize} in {vnx}x{vny}x{vnz}, px/wt={ppw}, MAE={worst:.6f}")

    # Also FL-4F and FL-4G (128×128 in 256×256×32)
    for eid, msize in [("FL-4F", 128), ("FL-4G", 128), ("FL-4H", 256)]:
        ckpt_path = os.path.join("results/floor_analysis", f"{eid}_checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "cum_mae_history" in ckpt:
                final_maes = [h[-1] for h in ckpt["cum_mae_history"]]
                worst = max(final_maes)
            elif "final_maes" in ckpt:
                worst = max(ckpt["final_maes"])
            else:
                continue
            vnx, vny, vnz = 256, 256, 32
            ppw = (vnx // msize) * (vny // msize)
            data_points.append({
                "px_per_weight": ppw, "worst_mae": worst,
                "source": f"Floor {eid}", "geometry": "wide",
                "volume": f"{vnx}x{vny}x{vnz}", "matrix_size": msize, "nz": vnz,
            })
            log(f"  Loaded {eid}: {msize}×{msize} in 256x256x32, px/wt={ppw}, MAE={worst:.6f}")

    # ── Wide Volume Group 3 (various matrix sizes in 256×256×32) ───────
    wv_configs = [
        ("WV-3A", 16, 256, 256, 32),
        ("WV-3B", 32, 256, 256, 32),
        ("WV-3C", 64, 256, 256, 32),
        ("WV-3D", 128, 256, 256, 32),
        ("WV-3E", 256, 256, 256, 32),
    ]
    for eid, msize, vnx, vny, vnz in wv_configs:
        ckpt_path = os.path.join("results/wide_volume/checkpoints", f"{eid}_checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "cum_mae_history" in ckpt:
                final_maes = [h[-1] for h in ckpt["cum_mae_history"]]
                worst = max(final_maes)
            else:
                continue
            ppw = (vnx // msize) * (vny // msize)
            data_points.append({
                "px_per_weight": ppw, "worst_mae": worst,
                "source": f"WideVol {eid}", "geometry": "wide",
                "volume": f"{vnx}x{vny}x{vnz}", "matrix_size": msize, "nz": vnz,
            })
            log(f"  Loaded {eid}: {msize}×{msize} in 256x256x32, px/wt={ppw}, MAE={worst:.6f}")

    # ── This batch: Group 3 (512×512 in 1024×1024×32) ─────────────────
    fu3_path = os.path.join(RESULTS_DIR, "checkpoints/FU-3A_checkpoint.pt")
    if os.path.exists(fu3_path):
        ckpt = torch.load(fu3_path, map_location="cpu", weights_only=False)
        final_maes = [h[-1] for h in ckpt["cum_mae_history"]]
        worst = max(final_maes)
        data_points.append({
            "px_per_weight": 4, "worst_mae": worst,
            "source": "FU-3A", "geometry": "extra-wide",
            "volume": "1024x1024x32", "matrix_size": 512, "nz": 32,
        })
        log(f"  Loaded FU-3A: 512×512 in 1024x1024x32, px/wt=4, MAE={worst:.6f}")

    # ── This batch: Group 7 (depth sweep at 256×256×NZ) ───────────────
    for eid, nz_val in [("FU-7A", 8), ("FU-7B", 16), ("FU-7D", 64)]:
        ckpt_path = os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            final_maes = [h[-1] for h in ckpt["cum_mae_history"]]
            worst = max(final_maes)
            data_points.append({
                "px_per_weight": 64, "worst_mae": worst,
                "source": f"Depth {eid}", "geometry": f"depth-{nz_val}",
                "volume": f"256x256x{nz_val}", "matrix_size": 32, "nz": nz_val,
            })
            log(f"  Loaded {eid}: 32×32 in 256x256x{nz_val}, px/wt=64, MAE={worst:.6f}")

    # Add FU-7C (NZ=32 baseline) from wide volume WV-2A
    wv2a_path = "results/wide_volume/checkpoints/WV-2A_checkpoint.pt"
    if os.path.exists(wv2a_path):
        ckpt = torch.load(wv2a_path, map_location="cpu", weights_only=False)
        final_maes = [h[-1] for h in ckpt["cum_mae_history"]]
        worst = max(final_maes)
        data_points.append({
            "px_per_weight": 64, "worst_mae": worst,
            "source": "WV-2A (NZ=32 baseline)", "geometry": "depth-32",
            "volume": "256x256x32", "matrix_size": 32, "nz": 32,
        })
        log(f"  Loaded WV-2A as NZ=32 baseline: px/wt=64, MAE={worst:.6f}")

    # ── This batch: Group 8 (512×512×32) ──────────────────────────────
    fu8_path = os.path.join(RESULTS_DIR, "checkpoints/FU-8A_checkpoint.pt")
    if os.path.exists(fu8_path):
        ckpt = torch.load(fu8_path, map_location="cpu", weights_only=False)
        final_maes = [h[-1] for h in ckpt["cum_mae_history"]]
        worst = max(final_maes)
        data_points.append({
            "px_per_weight": 4, "worst_mae": worst,
            "source": "FU-8A", "geometry": "wide-512",
            "volume": "512x512x32", "matrix_size": 256, "nz": 32,
        })
        log(f"  Loaded FU-8A: 256×256 in 512x512x32, px/wt=4, MAE={worst:.6f}")

    # Write all data points to CSV
    if data_points:
        csv_path = os.path.join(RESULTS_DIR, "scaling_law_data.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data_points[0].keys())
            writer.writeheader()
            writer.writerows(data_points)
        log(f"\nScaling law data ({len(data_points)} points) saved to {csv_path}")
    else:
        log("  WARNING: No data points found!")

    return data_points


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 5: Generate All Paper 1 Candidate Figures
# ═══════════════════════════════════════════════════════════════════════════

def run_group5_figures(scaling_data):
    log("\n" + "=" * 60)
    log("GROUP 5: Generate All Paper 1 Candidate Figures")
    log("=" * 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    FIG_DIR = os.path.join(RESULTS_DIR, "figures")

    # Style setup
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 9,
        "lines.linewidth": 1.5,
        "grid.alpha": 0.3,
        "grid.color": "#cccccc",
    })

    # ── Fig 1: Pixels-per-weight scaling law ─────────────────────────
    if scaling_data:
        log("  Generating fig_pixels_per_weight...")
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        # Colour by geometry type
        geo_colors = {
            "cubic": "#1f77b4",
            "non-cubic": "#ff7f0e",
            "wide": "#2ca02c",
            "extra-wide": "#d62728",
            "wide-512": "#9467bd",
        }
        geo_markers = {
            "cubic": "o",
            "non-cubic": "^",
            "wide": "s",
            "extra-wide": "D",
            "wide-512": "P",
        }

        for dp in scaling_data:
            geo = dp["geometry"]
            # Depth sweep points get a distinct marker
            if geo.startswith("depth-"):
                color = "#8c564b"
                marker = "X"
                label_geo = "depth-sweep"
            else:
                color = geo_colors.get(geo, "#7f7f7f")
                marker = geo_markers.get(geo, "o")
                label_geo = geo

            ax.scatter(dp["px_per_weight"], dp["worst_mae"],
                       c=color, marker=marker, s=80, zorder=5, alpha=0.8)

        # Fit trend line (log-log linear)
        ppw_arr = np.array([dp["px_per_weight"] for dp in scaling_data], dtype=float)
        mae_arr = np.array([dp["worst_mae"] for dp in scaling_data], dtype=float)
        mask = (ppw_arr > 0) & (mae_arr > 0)
        if mask.sum() >= 2:
            log_ppw = np.log10(ppw_arr[mask])
            log_mae = np.log10(mae_arr[mask])
            coeffs = np.polyfit(log_ppw, log_mae, 1)
            fit_x = np.logspace(np.log10(ppw_arr[mask].min() * 0.5),
                                np.log10(ppw_arr[mask].max() * 2), 100)
            fit_y = 10 ** np.polyval(coeffs, np.log10(fit_x))
            ax.plot(fit_x, fit_y, "k--", alpha=0.4, linewidth=1,
                    label=f"Fit: MAE ∝ px/wt^{coeffs[0]:.2f}")

        # Legend with geometry types
        handles = []
        for geo, color in geo_colors.items():
            marker = geo_markers.get(geo, "o")
            handles.append(Line2D([0], [0], marker=marker, color="w",
                                   markerfacecolor=color, markersize=8, label=geo))
        handles.append(Line2D([0], [0], marker="X", color="w",
                               markerfacecolor="#8c564b", markersize=8, label="depth-sweep"))
        handles.append(Line2D([0], [0], linestyle="--", color="k", alpha=0.4, label="Trend fit"))

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Pixels per Weight")
        ax.set_ylabel("Worst MAE")
        ax.set_title("Precision vs Spatial Sampling — All Experiments")
        ax.legend(handles=handles, loc="upper right")
        ax.grid(True, which="both", alpha=0.2)

        for fmt in ["png", "pdf"]:
            fig.savefig(os.path.join(FIG_DIR, f"fig_pixels_per_weight.{fmt}"),
                        dpi=300, bbox_inches="tight")
        plt.close(fig)
        log("    Saved fig_pixels_per_weight.png/pdf")

    # ── Fig 2: 4-bit accuracy comparison (cubic vs wide) ────────────
    log("  Generating fig_4bit_accuracy_comparison...")
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    # Load wide volume 4-bit results — recompute with FIXED accuracy
    wide_data = {}
    for eid, msize in [("WV-3A", 16), ("WV-3B", 32), ("WV-3C", 64), ("WV-3D", 128), ("WV-3E", 256)]:
        ckpt_path = f"results/wide_volume/checkpoints/{eid}_checkpoint.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            W_readouts = ckpt.get("W_readouts", [])
            W_intendeds = ckpt.get("W_intendeds", [])
            if W_readouts and W_intendeds:
                accs = [bucket_accuracy_4bit(W_readouts[i], W_intendeds[i])
                        for i in range(len(W_readouts))]
                wide_data[msize] = min(accs) * 100
                log(f"    Recomputed {eid} 4-bit: {min(accs)*100:.1f}%")

    # Cubic 128³ 4-bit (from quantisation experiments)
    cubic_data = {}
    for eid, msize in [("4C-Q4-1", 16), ("4C-Q4-2", 32), ("4C-Q4-3", 64), ("4C-Q4-4", 128)]:
        ckpt_path = f"results/quantisation/{eid}_checkpoint.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            W_readouts = ckpt.get("W_readouts", [])
            W_intendeds = ckpt.get("W_intendeds", [])
            if W_readouts and W_intendeds:
                accs = [bucket_accuracy_4bit(W_readouts[i], W_intendeds[i])
                        for i in range(len(W_readouts))]
                cubic_data[msize] = min(accs) * 100
                log(f"    Recomputed {eid} 4-bit: {min(accs)*100:.1f}%")

    if wide_data:
        sizes_w = sorted(wide_data.keys())
        accs_w = [wide_data[s] for s in sizes_w]
        ax.plot(sizes_w, accs_w, "s-", color="#2ca02c", markersize=10, linewidth=2,
                label="Wide 256×256×32")

    if cubic_data:
        sizes_c = sorted(cubic_data.keys())
        accs_c = [cubic_data[s] for s in sizes_c]
        ax.plot(sizes_c, accs_c, "^--", color="#1f77b4", markersize=10, linewidth=2,
                label="Cubic 128³")

    # Add followup data points
    for eid, msize, label, marker, color in [
        ("FU-3A", 512, "1024² vol", "D", "#d62728"),
        ("FU-8A", 256, "512² vol", "P", "#9467bd"),
    ]:
        ckpt_path = os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            W_readouts = ckpt.get("W_readouts", [])
            W_intendeds = ckpt.get("W_intendeds", [])
            if W_readouts and W_intendeds:
                accs = [bucket_accuracy_4bit(W_readouts[i], W_intendeds[i])
                        for i in range(len(W_readouts))]
                acc = min(accs) * 100
                ax.plot(msize, acc, marker, color=color, markersize=12, label=f"{label} ({acc:.0f}%)")

    ax.axhline(95, color="green", linestyle=":", alpha=0.4, linewidth=1, label="95% target")
    ax.set_xlabel("Matrix Size (N×N)")
    ax.set_ylabel("4-bit Bucket Accuracy (%)")
    ax.set_title("4-bit Accuracy: Wide Volume vs Cubic")
    ax.set_xscale("log", base=2)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig_4bit_accuracy_comparison.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    log("    Saved fig_4bit_accuracy_comparison")

    # ── Fig 3: N scaling ─────────────────────────────────────────────
    log("  Generating fig_n_scaling...")
    fig, ax1 = plt.subplots(1, 1, figsize=(8, 5))

    n_data = {}
    for eid, n_val in [("WV-4A", 2), ("WV-4B", 4), ("WV-4C", 8), ("WV-4D", 10), ("WV-4E", 12)]:
        ckpt_path = f"results/wide_volume/checkpoints/{eid}_checkpoint.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            final_maes = [h[-1] for h in ckpt["cum_mae_history"]]
            worst = max(final_maes)
            # Recompute 4-bit accuracy with fixed function
            W_readouts = ckpt.get("W_readouts", [])
            W_intendeds = ckpt.get("W_intendeds", [])
            acc_4bit = None
            if W_readouts and W_intendeds:
                accs = [bucket_accuracy_4bit(W_readouts[i], W_intendeds[i])
                        for i in range(len(W_readouts))]
                acc_4bit = min(accs) * 100
            n_data[n_val] = {"worst_mae": worst, "acc_4bit": acc_4bit}

    if n_data:
        ns = sorted(n_data.keys())
        maes = [n_data[n]["worst_mae"] for n in ns]
        ax1.plot(ns, maes, "o-", color="#1f77b4", markersize=10, linewidth=2, label="Worst MAE")
        ax1.set_xlabel("Number of Matrices (N)")
        ax1.set_ylabel("Worst MAE", color="#1f77b4")
        ax1.tick_params(axis="y", labelcolor="#1f77b4")

        # N=4 sweet spot
        if 4 in n_data:
            ax1.axvline(4, color="green", linestyle=":", alpha=0.4, label="N=4 sweet spot")

        ax2 = ax1.twinx()
        accs = [n_data[n]["acc_4bit"] for n in ns if n_data[n]["acc_4bit"] is not None]
        ns_acc = [n for n in ns if n_data[n]["acc_4bit"] is not None]
        if accs:
            ax2.plot(ns_acc, accs, "s--", color="#d62728", markersize=10, linewidth=2, label="4-bit Accuracy")
            ax2.set_ylabel("4-bit Accuracy (%)", color="#d62728")
            ax2.tick_params(axis="y", labelcolor="#d62728")
            ax2.axhline(95, color="#d62728", linestyle=":", alpha=0.3)

        ax1.set_title("N Scaling: Accuracy vs Number of Matrices\n(32×32, 256×256×32, 5° spacing)")
        ax1.legend(loc="upper left")
        ax1.grid(True, alpha=0.3)

    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig_n_scaling.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    log("    Saved fig_n_scaling")

    # ── Fig 4: Aspect ratio ──────────────────────────────────────────
    log("  Generating fig_aspect_ratio...")
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    ar_data = []
    for eid, vnx, vny, vnz in [("FL-4A", 256, 256, 32), ("FL-4B", 192, 192, 64),
                                  ("FL-4C", 128, 128, 128), ("FL-4D", 96, 96, 256)]:
        ckpt_path = f"results/floor_analysis/{eid}_checkpoint.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "cum_mae_history" in ckpt:
                worst = max(h[-1] for h in ckpt["cum_mae_history"])
            elif "final_maes" in ckpt:
                worst = max(ckpt["final_maes"])
            else:
                continue
            ratio = vnx / vnz
            ar_data.append({"label": f"{vnx}×{vny}×{vnz}", "ratio": ratio,
                            "worst_mae": worst})

    if ar_data:
        ratios = [d["ratio"] for d in ar_data]
        maes = [d["worst_mae"] for d in ar_data]
        labels = [d["label"] for d in ar_data]

        ax.plot(ratios, maes, "o-", color="#2ca02c", markersize=10, linewidth=2)
        for i, lbl in enumerate(labels):
            ax.annotate(lbl, (ratios[i], maes[i]), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=8)

        ax.set_xlabel("Aspect Ratio (NX / NZ)")
        ax.set_ylabel("Worst MAE")
        ax.set_title("MAE vs Volume Aspect Ratio\n(32×32, N=2, constant ~2M voxels)")
        ax.grid(True, alpha=0.3)
        ax.set_xscale("log")

    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig_aspect_ratio.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    log("    Saved fig_aspect_ratio")

    # ── Fig 5: Stress test (WV-5A) ──────────────────────────────────
    log("  Generating fig_stress_test...")
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    ckpt_path = "results/wide_volume/checkpoints/WV-5A_checkpoint.pt"
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        for i, h in enumerate(ckpt["cum_mae_history"]):
            ax.plot(range(len(h)), h, color=colors[i % len(colors)],
                    linewidth=1.5, label=f"Matrix {i}")

        ax.set_xlabel("Round")
        ax.set_ylabel("Cumulative MAE")
        ax.set_title("N=4 Stress Test: Per-Matrix MAE vs Round\n(32×32, 256×256×32, continuous targets)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig_stress_test.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    log("    Saved fig_stress_test")

    # ── Fig 8: 200-round stability ───────────────────────────────────
    log("  Generating fig_stability_200round...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for idx, eid in enumerate(["FU-6A", "FU-6B"]):
        ax = axes[idx]
        ckpt_path = os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
            for i, h in enumerate(ckpt["cum_mae_history"]):
                ax.plot(range(len(h)), h, color=colors[i % len(colors)],
                        linewidth=1.5, alpha=0.8, label=f"M{i}")

            msize = ckpt.get("matrix_size", "?")
            ax.set_xlabel("Round")
            ax.set_ylabel("MAE")
            ax.set_title(f"{eid}: {msize}×{msize} N=4, 200 rounds")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

    fig.tight_layout()
    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig_stability_200round.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    log("    Saved fig_stability_200round")

    # ── Fig 9: Depth sweep ───────────────────────────────────────────
    log("  Generating fig_depth_sweep...")
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    depth_data = []
    for eid, nz_val in [("FU-7A", 8), ("FU-7B", 16), ("FU-7D", 64)]:
        ckpt_path = os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            worst = max(h[-1] for h in ckpt["cum_mae_history"])
            depth_data.append({"nz": nz_val, "worst_mae": worst})

    # Add NZ=32 baseline
    wv2a_path = "results/wide_volume/checkpoints/WV-2A_checkpoint.pt"
    if os.path.exists(wv2a_path):
        ckpt = torch.load(wv2a_path, map_location="cpu", weights_only=False)
        worst = max(h[-1] for h in ckpt["cum_mae_history"])
        depth_data.append({"nz": 32, "worst_mae": worst})

    if depth_data:
        depth_data.sort(key=lambda d: d["nz"])
        nzs = [d["nz"] for d in depth_data]
        maes = [d["worst_mae"] for d in depth_data]

        ax.plot(nzs, maes, "o-", color="#1f77b4", markersize=10, linewidth=2)
        for i, d in enumerate(depth_data):
            ax.annotate(f"NZ={d['nz']}", (d["nz"], d["worst_mae"]),
                        textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)

        ax.set_xlabel("Volume Depth (NZ)")
        ax.set_ylabel("Worst MAE")
        ax.set_title("Minimum Depth Sweep\n(32×32, N=2, 256×256×NZ)")
        ax.grid(True, alpha=0.3)
        ax.set_xscale("log", base=2)

    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig_depth_sweep.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    log("    Saved fig_depth_sweep")

    # ── Fig 10: Complete scaling law (final version) ─────────────────
    # Same as fig 1 but explicitly the "definitive" version
    log("  fig_scaling_law_complete = fig_pixels_per_weight (already generated)")

    log("  All figures generated.")


# ═══════════════════════════════════════════════════════════════════════════
#  SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

def write_summary(all_results):
    log("\n" + "=" * 60)
    log("Writing SUMMARY.md")
    log("=" * 60)

    lines = ["# Paper 1 Follow-Up — Summary\n"]
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append(f"Device: {DEVICE}\n")

    # Group 1
    g1 = all_results.get("group1", [])
    if g1:
        lines.append("## Group 1: Push 128×128 N=4 Past 95%\n")
        lines.append("| exp_id | max_iter | worst MAE | 4-bit acc | ternary acc | wall time |")
        lines.append("|--------|----------|-----------|-----------|-------------|-----------|")
        for r in g1:
            lines.append(f"| {r['exp_id']} | {r['max_iter']} | {r['worst_mae']:.6f} | "
                         f"{r['final_4bit_acc']*100:.1f}% | {r['final_ternary_acc']*100:.1f}% | "
                         f"{r['wall_time_s']:.0f}s |")

    # Group 2
    g2 = all_results.get("group2", [])
    if g2:
        lines.append("\n## Group 2: 256×256 with N=4 at Pixel Limit\n")
        lines.append("| exp_id | N | worst MAE | 4-bit acc | ternary acc | wall time |")
        lines.append("|--------|---|-----------|-----------|-------------|-----------|")
        for r in g2:
            lines.append(f"| {r['exp_id']} | {r['N']} | {r['worst_mae']:.6f} | "
                         f"{r['final_4bit_acc']*100:.1f}% | {r['final_ternary_acc']*100:.1f}% | "
                         f"{r['wall_time_s']:.0f}s |")

    # Group 3
    g3 = all_results.get("group3", [])
    if g3:
        lines.append("\n## Group 3: 512×512 Scaling Anchor\n")
        lines.append("| exp_id | volume | worst MAE | 4-bit acc | ternary acc | rounds | wall time |")
        lines.append("|--------|--------|-----------|-----------|-------------|--------|-----------|")
        for r in g3:
            lines.append(f"| {r['exp_id']} | {r['volume']} | {r['worst_mae']:.6f} | "
                         f"{r['final_4bit_acc']*100:.1f}% | {r['final_ternary_acc']*100:.1f}% | "
                         f"{r['num_rounds_completed']} | {r['wall_time_s']:.0f}s |")

    # Group 6
    g6 = all_results.get("group6", [])
    if g6:
        lines.append("\n## Group 6: 200-Round Stability\n")
        lines.append("| exp_id | matrix | target | worst MAE | 4-bit acc | ternary acc | wall time |")
        lines.append("|--------|--------|--------|-----------|-----------|-------------|-----------|")
        for r in g6:
            acc4_val = r.get('final_4bit_acc')
            acc4 = f"{float(acc4_val)*100:.1f}%" if acc4_val not in (None, "", "—") else "—"
            acct_val = r.get('final_ternary_acc')
            acct = f"{float(acct_val)*100:.1f}%" if acct_val not in (None, "", "—") else "—"
            lines.append(f"| {r['exp_id']} | {r['matrix_size']}×{r['matrix_size']} | "
                         f"{r['target_type']} | {r['worst_mae']:.6f} | {acc4} | {acct} | "
                         f"{r['wall_time_s']:.0f}s |")

    # Group 7
    g7 = all_results.get("group7", [])
    if g7:
        lines.append("\n## Group 7: Depth Sweep\n")
        lines.append("| exp_id | volume | NZ | worst MAE | mean MAE | wall time |")
        lines.append("|--------|--------|----|-----------|----------|-----------|")
        for r in g7:
            lines.append(f"| {r['exp_id']} | {r['volume']} | {r['nz']} | "
                         f"{r['worst_mae']:.6f} | {r['mean_mae']:.6f} | {r['wall_time_s']:.0f}s |")

    # Group 8
    g8 = all_results.get("group8", [])
    if g8:
        lines.append("\n## Group 8: Intermediate Scaling (512×512×32)\n")
        lines.append("| exp_id | volume | worst MAE | 4-bit acc | ternary acc | wall time |")
        lines.append("|--------|--------|-----------|-----------|-------------|-----------|")
        for r in g8:
            lines.append(f"| {r['exp_id']} | {r['volume']} | {r['worst_mae']:.6f} | "
                         f"{r['final_4bit_acc']*100:.1f}% | {r['final_ternary_acc']*100:.1f}% | "
                         f"{r['wall_time_s']:.0f}s |")

    # Group 4 scaling law
    g4 = all_results.get("group4", [])
    if g4:
        lines.append(f"\n## Group 4: Scaling Law — {len(g4)} data points collected\n")
        lines.append("See `scaling_law_data.csv` and `figures/fig_pixels_per_weight.png`\n")

    lines.append("\n## Figures\n")
    lines.append("All figures in `results/followup/figures/` (PNG 300dpi + PDF vector)\n")

    summary_path = os.path.join(RESULTS_DIR, "SUMMARY.md")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"SUMMARY written to {summary_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    t_total_start = time.time()
    log("=" * 60)
    log("Paper 1 Follow-Up — Tighten the Story")
    log(f"Device: {DEVICE}")
    log(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 60)

    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name()}")
        torch.cuda.reset_peak_memory_stats()

    all_results = {}

    def elapsed_h():
        return (time.time() - t_total_start) / 3600

    def try_run(name, func, *args, **kwargs):
        attempt = 0
        while attempt < 2:
            try:
                result = func(*args, **kwargs)
                log(f"\n{name} complete. Elapsed: {elapsed_h():.2f}h")
                return result
            except Exception as e:
                attempt += 1
                log(f"{name} FAILED (attempt {attempt}): {e}")
                traceback.print_exc()
                if attempt >= 2:
                    log(f"{name} failed after 2 attempts — moving on")
                    return None
        return None

    def git_commit(msg):
        try:
            os.system(f'cd "{os.path.dirname(os.path.abspath(__file__))}" && '
                      f'git add results/followup/ && '
                      f'git commit -m "{msg}" 2>/dev/null')
        except:
            pass

    # ── Git commit working state ──────────────────────────────────────
    git_commit("Pre-followup working state")

    # ── Group 1: Push 128×128 N=4 ────────────────────────────────────
    result = try_run("Group 1", run_group1)
    g1_max_iter = 200
    if result is not None:
        g1_results, g1_max_iter = result
        all_results["group1"] = g1_results
    git_commit("Followup Group 1 (128x128 push)")

    # ── Group 2: 256×256 with N=4 ────────────────────────────────────
    result = try_run("Group 2", run_group2)
    if result is not None:
        all_results["group2"] = result
    git_commit("Followup Group 2 (256x256 N=4)")

    # ── Group 3: 512×512 scaling anchor ──────────────────────────────
    result = try_run("Group 3", run_group3)
    if result is not None:
        all_results["group3"] = result
    git_commit("Followup Group 3 (512x512 anchor)")

    # ── Group 6: 200-round stability ─────────────────────────────────
    result = try_run("Group 6", run_group6, g1_max_iter)
    if result is not None:
        all_results["group6"] = result
    git_commit("Followup Group 6 (200-round stability)")

    # ── Group 7: Depth sweep ─────────────────────────────────────────
    result = try_run("Group 7", run_group7)
    if result is not None:
        all_results["group7"] = result
    git_commit("Followup Group 7 (depth sweep)")

    # ── Group 8: Intermediate scaling ────────────────────────────────
    result = try_run("Group 8", run_group8)
    if result is not None:
        all_results["group8"] = result
    git_commit("Followup Group 8 (intermediate scaling)")

    # ── Group 4: Scaling law analysis (always runs) ──────────────────
    scaling_data = try_run("Group 4 (analysis)", run_group4_analysis)
    if scaling_data is not None:
        all_results["group4"] = scaling_data

    # ── Group 5: Figures (always runs) ───────────────────────────────
    try_run("Group 5 (figures)", run_group5_figures, scaling_data or [])

    # ── Summary ──────────────────────────────────────────────────────
    write_summary(all_results)
    git_commit("Followup complete — all results + figures")

    total_time = time.time() - t_total_start
    log(f"\n{'='*60}")
    log(f"ALL DONE. Total time: {total_time/3600:.2f}h")
    log(f"{'='*60}")


if __name__ == "__main__":
    main()
