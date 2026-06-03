"""
Quantisation Experiments — Tier 1 (analysis) + Tier 2A (4-bit) + Tier 2B (ternary).

Extends Phase 4C with quantised weight targets to test whether discrete targets
shift the precision frontier for holographic weight storage.
"""

import torch
import numpy as np
import math
import time
import json
import os
import sys
import csv
import traceback
from datetime import datetime
from scipy.special import erf

import matplotlib


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Project imports ──────────────────────────────────────────────────────────
from config import DEVICE, DTYPE_REAL, SEED, NX, NY, N0, DN_MAX, WAVELENGTH, VOXEL_SIZE
from bpm import make_input_field, bpm_forward, readout_weights, get_transfer_function
from experiment_phase4 import (
    compute_angles, create_volume, create_readout_params,
    forward_at_angle, readout_at_angle,
    encode_matrices_jointly, multi_targeted_update,
    DEFAULT_NZ, DEFAULT_DN_MAX, DEFAULT_SPACING_DEG,
    DEFAULT_ENCODE_LR, DEFAULT_ENCODE_MAX_ITER, DEFAULT_ENCODE_PATIENCE,
    DEFAULT_ENCODE_CONVERGENCE_MAE,
    DEFAULT_UPDATE_LR, DEFAULT_UPDATE_MAX_ITER, DEFAULT_UPDATE_PATIENCE,
    DEFAULT_UPDATE_CONVERGENCE_MAE, DEFAULT_UPDATE_ALPHA, DEFAULT_UPDATE_BETA,
)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results", "quantisation")
PHASE4_DIR = os.path.join(BASE_DIR, "results", "phase4")
CHECKPOINT_DIR = os.path.join(PHASE4_DIR, "checkpoints")
LOG_PATH = os.path.join(RESULTS_DIR, "research_log.md")

os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Quantisation Levels ──────────────────────────────────────────────────────
LEVELS_4BIT = np.linspace(-1, 1, 16)
LEVELS_3BIT = np.linspace(-1, 1, 8)
LEVELS_2BIT = np.linspace(-1, 1, 4)
LEVELS_TERNARY = np.array([-1.0, 0.0, 1.0])

QUANT_CONFIGS = {
    "4-bit": {"levels": LEVELS_4BIT, "n_levels": 16, "half_bucket": 1/15},
    "3-bit": {"levels": LEVELS_3BIT, "n_levels": 8, "half_bucket": 1/7},
    "2-bit": {"levels": LEVELS_2BIT, "n_levels": 4, "half_bucket": 1/3},
    "ternary": {"levels": LEVELS_TERNARY, "n_levels": 3, "half_bucket": 0.5},
}


def log(msg):
    """Print and append to research log."""
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# BUCKET ACCURACY UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def snap_to_levels(values, levels):
    """Snap each value to the nearest level."""
    values_np = np.asarray(values).reshape(-1, 1)
    levels_np = np.asarray(levels).reshape(1, -1)
    idx = np.argmin(np.abs(values_np - levels_np), axis=1)
    return levels_np.ravel()[idx].reshape(np.asarray(values).shape)


def bucket_accuracy_levels(W_readout, W_intended, levels):
    """Exact bucket accuracy: snap both to nearest level, compare."""
    readout_snapped = snap_to_levels(W_readout, levels)
    intended_snapped = snap_to_levels(W_intended, levels)
    return (readout_snapped == intended_snapped).mean()


def bucket_accuracy_ternary(W_readout, W_intended):
    """Ternary bucket accuracy using ±0.5 thresholds."""
    W_r = np.asarray(W_readout)
    readout_class = np.where(W_r > 0.5, 1.0, np.where(W_r < -0.5, -1.0, 0.0))
    return (readout_class == np.asarray(W_intended)).mean()


def bucket_accuracy_analytical(mae, half_bucket):
    """Estimate bucket accuracy from MAE assuming ~normal error distribution."""
    if mae < 1e-10:
        return 1.0
    return erf(half_bucket / (mae * math.sqrt(2)))


def mean_margin_to_boundary(W_readout, W_intended, levels):
    """Mean distance from readout to nearest wrong bucket boundary."""
    readout_snapped = snap_to_levels(W_readout, levels)
    intended_snapped = snap_to_levels(W_intended, levels)
    half_bucket = (levels[1] - levels[0]) / 2 if len(levels) > 1 else 0.5
    errors = np.abs(np.asarray(W_readout) - intended_snapped)
    margins = half_bucket - errors
    return margins.mean()


# ══════════════════════════════════════════════════════════════════════════════
# TIER 1: RECAST EXISTING RESULTS
# ══════════════════════════════════════════════════════════════════════════════

def tier1_method_a(exp_id, ckpt_path, round_num):
    """Reconstruct W_readout from checkpoint via BPM forward pass."""
    log(f"  Method A: {exp_id} (checkpoint round {round_num})")
    ckpt = torch.load(ckpt_path, weights_only=False, map_location=DEVICE)

    volume = ckpt["volume"].to(DEVICE)
    if not volume.requires_grad:
        volume = volume.requires_grad_(False)
    W_intendeds = [w.to(DEVICE) for w in ckpt["W_intendeds"]]
    biases = [b.to(DEVICE) for b in ckpt["biases"]]
    scales = [s.to(DEVICE) for s in ckpt["scales"]]
    N = len(W_intendeds)
    rows, cols = W_intendeds[0].shape

    angles = compute_angles(N, DEFAULT_SPACING_DEG)

    results = []
    with torch.no_grad():
        for i in range(N):
            W_read = readout_at_angle(volume, angles[i], biases[i], scales[i], rows, cols)
            W_read_np = W_read.cpu().numpy()
            W_int_np = W_intendeds[i].cpu().numpy()
            mae = np.abs(W_read_np - W_int_np).mean()

            for qname, qcfg in QUANT_CONFIGS.items():
                if qname == "ternary":
                    acc = bucket_accuracy_ternary(W_read_np, snap_to_levels(W_int_np, qcfg["levels"]))
                else:
                    acc = bucket_accuracy_levels(W_read_np, W_int_np, qcfg["levels"])
                margin = mean_margin_to_boundary(W_read_np, W_int_np, qcfg["levels"])

                results.append({
                    "exp_id": exp_id,
                    "matrix_idx": i,
                    "matrix_size": f"{rows}x{cols}",
                    "round": round_num,
                    "method": "A (exact)",
                    "mae": mae,
                    "quant_level": qname,
                    "bucket_accuracy": acc,
                    "margin": margin,
                })

            log(f"    Matrix {i}: MAE={mae:.4f}")

    return results


def tier1_method_b(exp_id, history_path):
    """Estimate bucket accuracy analytically from MAE."""
    log(f"  Method B: {exp_id} (analytical from MAE)")
    with open(history_path) as f:
        hist = json.load(f)

    args = hist.get("args", {})
    rows = args.get("matrix_rows", 16)
    cols = args.get("matrix_cols", 16)
    final_maes = hist["final_maes"]
    N = len(final_maes)
    num_rounds = args.get("num_rounds", 50)

    results = []
    for i in range(N):
        mae = final_maes[i]
        for qname, qcfg in QUANT_CONFIGS.items():
            acc = bucket_accuracy_analytical(mae, qcfg["half_bucket"])
            results.append({
                "exp_id": exp_id,
                "matrix_idx": i,
                "matrix_size": f"{rows}x{cols}",
                "round": num_rounds,
                "method": "B (estimated)",
                "mae": mae,
                "quant_level": qname,
                "bucket_accuracy": acc,
                "margin": None,
            })

        log(f"    Matrix {i}: MAE={mae:.4f}")

    return results


def run_tier1():
    """Tier 1: Recast all Phase 4 results as bucket accuracy."""
    log("=" * 60)
    log("TIER 1: Recasting Phase 4 results as bucket classification accuracy")
    log("=" * 60)
    t_start = time.time()

    all_results = []

    # Method A experiments (have checkpoints)
    method_a_exps = [
        ("4D-1", os.path.join(CHECKPOINT_DIR, "4D-1_round200.pt"), 200),
        ("4D-2", os.path.join(CHECKPOINT_DIR, "4D-2_round500.pt"), 500),
        ("4E-1", os.path.join(CHECKPOINT_DIR, "4E-1_round50.pt"), 50),
    ]

    for exp_id, ckpt_path, round_num in method_a_exps:
        if os.path.exists(ckpt_path):
            try:
                results = tier1_method_a(exp_id, ckpt_path, round_num)
                all_results.extend(results)
            except Exception as e:
                log(f"  ERROR in Method A for {exp_id}: {e}")
                traceback.print_exc()
        else:
            log(f"  SKIP {exp_id}: checkpoint not found at {ckpt_path}")

    # Method B experiments (history JSON only)
    method_b_exps = [
        "4A-0", "4A-2", "4B-2",
        "4C-1", "4C-2", "4C-3", "4C-4", "4C-6",
    ]

    for exp_id in method_b_exps:
        hist_path = os.path.join(PHASE4_DIR, f"{exp_id}_history.json")
        if os.path.exists(hist_path):
            try:
                results = tier1_method_b(exp_id, hist_path)
                all_results.extend(results)
            except Exception as e:
                log(f"  ERROR in Method B for {exp_id}: {e}")
                traceback.print_exc()
        else:
            log(f"  SKIP {exp_id}: history not found")

    # Save CSV
    csv_path = os.path.join(RESULTS_DIR, "tier1_analysis.csv")
    fieldnames = ["exp_id", "matrix_idx", "matrix_size", "round", "method",
                  "mae", "quant_level", "bucket_accuracy", "margin"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    log(f"Saved: {csv_path}")

    # Generate plots
    _plot_tier1(all_results)

    # Generate summary
    _write_tier1_summary(all_results)

    elapsed = time.time() - t_start
    log(f"Tier 1 completed in {elapsed:.1f}s")

    return all_results


def _plot_tier1(results):
    """Plot accuracy vs bit-depth for each experiment, differentiated by method."""
    fig, ax = plt.subplots(figsize=(10, 6))

    quant_order = ["ternary", "2-bit", "3-bit", "4-bit"]
    x_positions = {q: i for i, q in enumerate(quant_order)}

    # Group by exp_id, take worst-matrix accuracy
    from collections import defaultdict
    exp_data = defaultdict(lambda: defaultdict(list))
    exp_methods = {}
    exp_sizes = {}

    for r in results:
        exp_data[r["exp_id"]][r["quant_level"]].append(r["bucket_accuracy"])
        exp_methods[r["exp_id"]] = r["method"]
        exp_sizes[r["exp_id"]] = r["matrix_size"]

    # Color by matrix size
    size_colors = {
        "16x16": "#22c55e",
        "32x32": "#2563eb",
        "64x64": "#f59e0b",
        "128x128": "#dc2626",
    }

    plotted_labels = set()
    for exp_id in sorted(exp_data.keys()):
        is_exact = "A" in exp_methods[exp_id]
        marker = "o" if is_exact else "^"
        linestyle = "-" if is_exact else "--"
        size = exp_sizes[exp_id]
        color = size_colors.get(size, "#6b7280")

        xs = []
        ys = []
        for q in quant_order:
            if q in exp_data[exp_id]:
                xs.append(x_positions[q])
                # worst-matrix accuracy
                ys.append(min(exp_data[exp_id][q]))

        label_key = f"{size} ({'exact' if is_exact else 'est.'})"
        if label_key not in plotted_labels:
            label = label_key
            plotted_labels.add(label_key)
        else:
            label = None

        ax.plot(xs, [y * 100 for y in ys], marker=marker, linestyle=linestyle,
                color=color, markersize=6, linewidth=1.5, alpha=0.8, label=label)

    ax.axhline(y=95, color="#9ca3af", linestyle=":", linewidth=1, alpha=0.7)
    ax.text(3.1, 95.5, "95%", color="#9ca3af", fontsize=9)

    ax.set_xticks(range(len(quant_order)))
    ax.set_xticklabels(quant_order)
    ax.set_xlabel("Quantisation Level", fontsize=11)
    ax.set_ylabel("Bucket Accuracy (%)", fontsize=11)
    ax.set_title("Tier 1: Phase 4 Results Recast as Bucket Classification Accuracy", fontsize=13)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "tier1_accuracy_vs_bitdepth.png")
    plt.savefig(path, dpi=150)
    plt.close()
    log(f"Saved: {path}")


def _write_tier1_summary(results):
    """Write human-readable Tier 1 summary."""
    path = os.path.join(RESULTS_DIR, "tier1_summary.md")
    with open(path, "w") as f:
        f.write("# Tier 1: Phase 4 Results Recast as Bucket Accuracy\n\n")
        f.write("Method A = exact (BPM reconstruction from checkpoint)\n")
        f.write("Method B = analytical estimate from MAE (assumes ~normal error distribution)\n\n")

        f.write("| Experiment | Matrix | MAE | Method | Ternary | 2-bit | 3-bit | 4-bit |\n")
        f.write("|------------|--------|-----|--------|---------|-------|-------|-------|\n")

        # Group by exp_id + matrix_idx
        from collections import defaultdict
        grouped = defaultdict(dict)
        for r in results:
            key = (r["exp_id"], r["matrix_idx"])
            grouped[key][r["quant_level"]] = r

        for key in sorted(grouped.keys()):
            qd = grouped[key]
            any_r = next(iter(qd.values()))
            accs = {q: qd[q]["bucket_accuracy"] * 100 if q in qd else 0 for q in ["ternary", "2-bit", "3-bit", "4-bit"]}
            f.write(f"| {any_r['exp_id']} M{any_r['matrix_idx']} | {any_r['matrix_size']} | "
                    f"{any_r['mae']:.4f} | {any_r['method'][:1]} | "
                    f"{accs['ternary']:.1f}% | {accs['2-bit']:.1f}% | {accs['3-bit']:.1f}% | {accs['4-bit']:.1f}% |\n")

        f.write("\n**Key finding:** 128×128 matrix (MAE=0.117) shows "
                f"{bucket_accuracy_analytical(0.117, 0.5)*100:.1f}% ternary accuracy analytically. "
                "Tier 2 will confirm empirically.\n")

    log(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# TIER 2: QUANTISED TARGET EXPERIMENTS
# ══════════════════════════════════════════════════════════════════════════════

def generate_quantised_targets(rows, cols, quant_mode, rng):
    """Generate a weight matrix with quantised target values."""
    if quant_mode == "4bit":
        W = rng.choice(LEVELS_4BIT, size=(rows, cols)).astype(np.float32)
    elif quant_mode == "ternary":
        W = rng.choice(LEVELS_TERNARY, size=(rows, cols)).astype(np.float32)
    else:
        raise ValueError(f"Unknown quant_mode: {quant_mode}")
    return torch.from_numpy(W)


def generate_quantised_update_values(k, quant_mode, rng):
    """Generate k new weight values from the quantised set."""
    if quant_mode == "4bit":
        vals = rng.choice(LEVELS_4BIT, size=k).astype(np.float32)
    elif quant_mode == "ternary":
        vals = rng.choice(LEVELS_TERNARY, size=k).astype(np.float32)
    else:
        raise ValueError(f"Unknown quant_mode: {quant_mode}")
    return torch.from_numpy(vals)


def compute_bucket_metrics(W_readout_np, W_intended_np, quant_mode):
    """Compute bucket accuracy and MAE for a readout vs intended."""
    mae = np.abs(W_readout_np - W_intended_np).mean()

    if quant_mode == "4bit":
        acc = bucket_accuracy_levels(W_readout_np, W_intended_np, LEVELS_4BIT)
    elif quant_mode == "ternary":
        acc = bucket_accuracy_ternary(W_readout_np, W_intended_np)
    else:
        acc = 0.0

    return mae, acc


def run_quantised_experiment(exp_id, matrix_size, quant_mode, seed=SEED,
                              volume_size=128, n_matrices=2, spacing_deg=5.0,
                              num_rounds=50, k=5, max_iter=750, dn_max=0.05):
    """Run a single quantised-target experiment (analogous to Phase 4C)."""
    log(f"\n{'='*60}")
    log(f"Experiment: {exp_id}")
    log(f"  Matrix: {matrix_size}x{matrix_size}, Volume: {volume_size}³")
    log(f"  Quant: {quant_mode}, N={n_matrices}, {num_rounds} rounds, k={k}")
    log(f"{'='*60}")

    t_start = time.time()
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)

    rows = cols = matrix_size
    nx = ny = nz = volume_size
    N = n_matrices

    # Validate: matrix must fit in volume spatial dims (each region needs >=1 pixel)
    if matrix_size > nx or matrix_size > ny:
        log(f"  IMPOSSIBLE: {matrix_size}x{matrix_size} matrix cannot fit in {nx}x{ny} volume "
            f"(need >=1 pixel per readout region, but {nx}//{matrix_size}=0)")
        return {
            "exp_id": exp_id, "matrix_size": matrix_size, "quant_mode": quant_mode,
            "worst_mae": float("nan"), "mean_mae": float("nan"),
            "worst_acc": 0.0, "mean_acc": 0.0,
            "total_time": 0.0, "encode_time": 0.0,
            "status": "IMPOSSIBLE",
        }

    angles = compute_angles(N, spacing_deg)

    # Generate quantised initial matrices
    W_inits = [generate_quantised_targets(rows, cols, quant_mode, rng) for _ in range(N)]

    # Pre-generate update schedule
    all_positions = [(r, c) for r in range(rows) for c in range(cols)]
    rounds_data = []
    for _ in range(num_rounds):
        round_updates = []
        for _ in range(N):
            perm = rng.permutation(len(all_positions))[:k]
            changed = [all_positions[p] for p in perm]
            new_vals = generate_quantised_update_values(k, quant_mode, rng)
            round_updates.append({"changed": changed, "new_vals": new_vals})
        rounds_data.append(round_updates)

    # ── Encoding ──
    log("  Encoding...")
    volume = create_volume(nx, ny, nz)
    biases = []
    scales_list = []
    for _ in range(N):
        b, s = create_readout_params()
        biases.append(b)
        scales_list.append(s)

    volume, biases, scales_list = encode_matrices_jointly(
        volume, W_inits, angles, biases, scales_list, rows, cols, dn_max,
        verbose=True)

    # Measure initial encoding MAE
    init_maes = []
    with torch.no_grad():
        for i in range(N):
            W_read = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
            mae = (W_read - W_inits[i].to(DEVICE)).abs().mean().item()
            init_maes.append(mae)
            log(f"  Matrix {i} initial MAE: {mae:.6f}")

    encode_time = time.time() - t_start

    # ── Updates ──
    log(f"  Starting {num_rounds} update rounds...")
    W_intendeds = [W.clone().to(DEVICE) for W in W_inits]

    history = {
        "cum_mae_history": [[] for _ in range(N)],
        "bucket_acc_history": [[] for _ in range(N)],
        "solver_iters_history": [],
        "round_times": [],
    }

    for t in range(num_rounds):
        t_round = time.time()
        round_iters = 0

        for i in range(N):
            rd = rounds_data[t][i]

            volume = multi_targeted_update(
                volume, angles, biases, scales_list,
                update_idx=i,
                changed_indices=rd["changed"],
                new_values=rd["new_vals"],
                W_intendeds=W_intendeds,
                rows=rows, cols=cols, dn_max=dn_max,
                max_iter=max_iter)

            for idx, (r, c) in enumerate(rd["changed"]):
                W_intendeds[i][r, c] = rd["new_vals"][idx]

        # Measure
        with torch.no_grad():
            for i in range(N):
                W_read = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                W_read_np = W_read.cpu().numpy()
                W_int_np = W_intendeds[i].cpu().numpy()
                mae, acc = compute_bucket_metrics(W_read_np, W_int_np, quant_mode)
                history["cum_mae_history"][i].append(mae)
                history["bucket_acc_history"][i].append(acc)

        round_time = time.time() - t_round
        history["round_times"].append(round_time)

        if t % 5 == 0 or t == num_rounds - 1:
            mae_str = " | ".join(f"M{i}:{history['cum_mae_history'][i][-1]:.4f}" for i in range(N))
            acc_str = " | ".join(f"{history['bucket_acc_history'][i][-1]*100:.1f}%" for i in range(N))
            log(f"  Round {t:3d} | MAE: {mae_str} | Acc: {acc_str} | {round_time:.1f}s")

    total_time = time.time() - t_start

    # Final readout for checkpoint
    with torch.no_grad():
        W_readouts = []
        for i in range(N):
            W_read = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
            W_readouts.append(W_read.cpu())

    # Final metrics
    final_maes = [history["cum_mae_history"][i][-1] for i in range(N)]
    final_accs = [history["bucket_acc_history"][i][-1] for i in range(N)]
    worst_mae = max(final_maes)
    worst_acc = min(final_accs)

    log(f"\n  RESULT: {exp_id}")
    log(f"    Worst MAE: {worst_mae:.6f}")
    log(f"    Worst bucket accuracy: {worst_acc*100:.2f}%")
    log(f"    Total time: {total_time:.1f}s ({total_time/60:.1f}m)")

    # Save checkpoint (including W_readout!)
    ckpt_path = os.path.join(RESULTS_DIR, f"{exp_id}_checkpoint.pt")
    torch.save({
        "exp_id": exp_id,
        "round": num_rounds - 1,
        "volume": volume.detach().cpu(),
        "W_intendeds": [W.cpu() for W in W_intendeds],
        "W_readouts": [W.cpu() for W in W_readouts],
        "biases": [b.cpu() for b in biases],
        "scales": [s.cpu() for s in scales_list],
        "cum_mae_history": history["cum_mae_history"],
        "bucket_acc_history": history["bucket_acc_history"],
        "round_times": history["round_times"],
        "init_maes": init_maes,
        "final_maes": final_maes,
        "final_accs": final_accs,
        "quant_mode": quant_mode,
        "matrix_size": matrix_size,
        "total_time": total_time,
        "encode_time": encode_time,
    }, ckpt_path)
    log(f"  Checkpoint saved: {ckpt_path}")

    # Save history JSON
    hist_path = os.path.join(RESULTS_DIR, f"{exp_id}_history.json")
    with open(hist_path, "w") as f:
        json.dump({
            "cum_mae_history": history["cum_mae_history"],
            "bucket_acc_history": history["bucket_acc_history"],
            "round_times": history["round_times"],
            "init_maes": init_maes,
            "final_maes": final_maes,
            "final_accs": final_accs,
            "args": {
                "exp_id": exp_id,
                "quant_mode": quant_mode,
                "matrix_rows": matrix_size,
                "matrix_cols": matrix_size,
                "volume_nx": volume_size,
                "volume_ny": volume_size,
                "volume_nz": volume_size,
                "n_matrices": n_matrices,
                "spacing_deg": spacing_deg,
                "num_rounds": num_rounds,
                "weights_per_update": k,
                "update_max_iter": max_iter,
                "seed": seed,
            },
        }, f, indent=2, cls=NumpyEncoder)

    return {
        "exp_id": exp_id,
        "matrix_size": matrix_size,
        "quant_mode": quant_mode,
        "worst_mae": worst_mae,
        "mean_mae": sum(final_maes) / N,
        "worst_acc": worst_acc,
        "mean_acc": sum(final_accs) / N,
        "total_time": total_time,
        "encode_time": encode_time,
    }


# ══════════════════════════════════════════════════════════════════════════════
# TIER 2A: 4-BIT EXPERIMENTS
# ══════════════════════════════════════════════════════════════════════════════

TIER2A_EXPERIMENTS = [
    {"exp_id": "4C-Q4-1", "matrix_size": 16},
    {"exp_id": "4C-Q4-2", "matrix_size": 32},
    {"exp_id": "4C-Q4-3", "matrix_size": 64},
    {"exp_id": "4C-Q4-4", "matrix_size": 128},
    {"exp_id": "4C-Q4-5", "matrix_size": 256},
]

TIER2B_EXPERIMENTS = [
    {"exp_id": "4C-QT-1", "matrix_size": 16},
    {"exp_id": "4C-QT-2", "matrix_size": 32},
    {"exp_id": "4C-QT-3", "matrix_size": 64},
    {"exp_id": "4C-QT-4", "matrix_size": 128},
    {"exp_id": "4C-QT-5", "matrix_size": 256},
    {"exp_id": "4C-QT-6", "matrix_size": 512},
]


def run_tier2a(time_budget_s=5*3600):
    """Run all 4-bit quantised target experiments."""
    log("\n" + "=" * 60)
    log("TIER 2A: 4-bit quantised target experiments (4C-Q4)")
    log("=" * 60)

    t_start = time.time()
    results = []
    completed_path = os.path.join(RESULTS_DIR, "tier2a_completed.json")

    # Resume support
    completed_ids = set()
    if os.path.exists(completed_path):
        with open(completed_path) as f:
            completed_ids = set(json.load(f))
        log(f"  Resuming: {len(completed_ids)} experiments already done")

    for exp_cfg in TIER2A_EXPERIMENTS:
        exp_id = exp_cfg["exp_id"]

        if exp_id in completed_ids:
            # Load existing results
            hist_path = os.path.join(RESULTS_DIR, f"{exp_id}_history.json")
            if os.path.exists(hist_path):
                with open(hist_path) as f:
                    h = json.load(f)
                results.append({
                    "exp_id": exp_id,
                    "matrix_size": exp_cfg["matrix_size"],
                    "quant_mode": "4bit",
                    "worst_mae": max(h["final_maes"]),
                    "mean_mae": sum(h["final_maes"]) / len(h["final_maes"]),
                    "worst_acc": min(h["final_accs"]),
                    "mean_acc": sum(h["final_accs"]) / len(h["final_accs"]),
                    "total_time": sum(h.get("round_times", [0])),
                })
                log(f"  Loaded cached result for {exp_id}")
                continue

        # Gating: check if we've exceeded budget
        elapsed = time.time() - t_start
        remaining = time_budget_s - elapsed
        if remaining < 600 and exp_cfg["matrix_size"] >= 256:
            log(f"  SKIPPING {exp_id} (matrix_size={exp_cfg['matrix_size']}) — insufficient time budget")
            continue

        # Check if previous experiment took too long (>2h gate)
        if results and results[-1].get("total_time", 0) > 7200:
            if exp_cfg["matrix_size"] >= 256:
                log(f"  SKIPPING {exp_id} — previous experiment took >{results[-1]['total_time']/3600:.1f}h")
                continue

        try:
            result = run_quantised_experiment(
                exp_id=exp_id,
                matrix_size=exp_cfg["matrix_size"],
                quant_mode="4bit",
            )
            results.append(result)

            completed_ids.add(exp_id)
            with open(completed_path, "w") as f:
                json.dump(list(completed_ids), f)

        except Exception as e:
            log(f"  ERROR in {exp_id}: {e}")
            traceback.print_exc()
            # Try once more
            try:
                log(f"  RETRY {exp_id}...")
                torch.cuda.empty_cache()
                result = run_quantised_experiment(
                    exp_id=exp_id,
                    matrix_size=exp_cfg["matrix_size"],
                    quant_mode="4bit",
                )
                results.append(result)
                completed_ids.add(exp_id)
                with open(completed_path, "w") as f:
                    json.dump(list(completed_ids), f)
            except Exception as e2:
                log(f"  RETRY FAILED for {exp_id}: {e2}")
                traceback.print_exc()

    # Save CSV
    _save_tier2_csv(results, "4c_q4_results.csv")

    # Plot
    if results:
        _plot_tier2a(results)

    total_time = time.time() - t_start
    log(f"\nTier 2A total time: {total_time:.1f}s ({total_time/60:.1f}m)")
    return results, total_time


def run_tier2b(time_budget_s=4*3600, skip_small=False):
    """Run all ternary quantised target experiments."""
    log("\n" + "=" * 60)
    log("TIER 2B: Ternary quantised target experiments (4C-QT)")
    log("=" * 60)

    t_start = time.time()
    results = []
    completed_path = os.path.join(RESULTS_DIR, "tier2b_completed.json")

    completed_ids = set()
    if os.path.exists(completed_path):
        with open(completed_path) as f:
            completed_ids = set(json.load(f))
        log(f"  Resuming: {len(completed_ids)} experiments already done")

    experiments = TIER2B_EXPERIMENTS
    if skip_small:
        experiments = [e for e in experiments if e["matrix_size"] >= 128]
        log(f"  Skipping small sizes (budget constraint) — running 128+ only")

    for exp_cfg in experiments:
        exp_id = exp_cfg["exp_id"]

        if exp_id in completed_ids:
            hist_path = os.path.join(RESULTS_DIR, f"{exp_id}_history.json")
            if os.path.exists(hist_path):
                with open(hist_path) as f:
                    h = json.load(f)
                results.append({
                    "exp_id": exp_id,
                    "matrix_size": exp_cfg["matrix_size"],
                    "quant_mode": "ternary",
                    "worst_mae": max(h["final_maes"]),
                    "mean_mae": sum(h["final_maes"]) / len(h["final_maes"]),
                    "worst_acc": min(h["final_accs"]),
                    "mean_acc": sum(h["final_accs"]) / len(h["final_accs"]),
                    "total_time": sum(h.get("round_times", [0])),
                })
                log(f"  Loaded cached result for {exp_id}")
                continue

        elapsed = time.time() - t_start
        remaining = time_budget_s - elapsed
        if remaining < 600 and exp_cfg["matrix_size"] >= 512:
            log(f"  SKIPPING {exp_id} (matrix_size={exp_cfg['matrix_size']}) — insufficient time budget")
            continue

        if results and results[-1].get("total_time", 0) > 7200:
            if exp_cfg["matrix_size"] >= 512:
                log(f"  SKIPPING {exp_id} — previous experiment took too long")
                continue

        try:
            result = run_quantised_experiment(
                exp_id=exp_id,
                matrix_size=exp_cfg["matrix_size"],
                quant_mode="ternary",
            )
            results.append(result)

            completed_ids.add(exp_id)
            with open(completed_path, "w") as f:
                json.dump(list(completed_ids), f)

        except Exception as e:
            log(f"  ERROR in {exp_id}: {e}")
            traceback.print_exc()
            try:
                log(f"  RETRY {exp_id}...")
                torch.cuda.empty_cache()
                result = run_quantised_experiment(
                    exp_id=exp_id,
                    matrix_size=exp_cfg["matrix_size"],
                    quant_mode="ternary",
                )
                results.append(result)
                completed_ids.add(exp_id)
                with open(completed_path, "w") as f:
                    json.dump(list(completed_ids), f)
            except Exception as e2:
                log(f"  RETRY FAILED for {exp_id}: {e2}")
                traceback.print_exc()

    _save_tier2_csv(results, "4c_qt_results.csv")

    if results:
        _plot_tier2b(results)

    total_time = time.time() - t_start
    log(f"\nTier 2B total time: {total_time:.1f}s ({total_time/60:.1f}m)")
    return results, total_time


# ══════════════════════════════════════════════════════════════════════════════
# CSV / PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def _save_tier2_csv(results, filename):
    csv_path = os.path.join(RESULTS_DIR, filename)
    fieldnames = ["exp_id", "matrix_size", "quant_mode", "worst_mae", "mean_mae",
                  "worst_acc", "mean_acc", "total_time"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    log(f"Saved: {csv_path}")


def _plot_tier2a(results):
    """Plot 4-bit bucket accuracy vs matrix size, overlaid with continuous 4C MAE."""
    fig, ax1 = plt.subplots(figsize=(9, 6))

    # Continuous 4C reference (MAE)
    cont_sizes = [16, 32, 64, 128]
    cont_maes = [0.039311, 0.073927, 0.096134, 0.117108]
    ax1.plot(cont_sizes, cont_maes, 's--', color='#9ca3af', markersize=8,
             linewidth=2, label='4C continuous MAE', zorder=3)
    ax1.set_ylabel('MAE (continuous)', fontsize=11, color='#9ca3af')
    ax1.tick_params(axis='y', labelcolor='#9ca3af')
    ax1.set_ylim(0, 0.20)
    ax1.axhline(y=0.1, color='#9ca3af', linestyle=':', linewidth=1, alpha=0.5)

    # 4-bit accuracy on secondary axis
    ax2 = ax1.twinx()
    q4_sizes = [r["matrix_size"] for r in results]
    q4_accs = [r["worst_acc"] * 100 for r in results]
    q4_maes = [r["worst_mae"] for r in results]

    ax2.plot(q4_sizes, q4_accs, 'o-', color='#2563eb', markersize=8,
             linewidth=2, label='4-bit bucket accuracy', zorder=5)
    ax2.set_ylabel('4-bit Bucket Accuracy (%)', fontsize=11, color='#2563eb')
    ax2.tick_params(axis='y', labelcolor='#2563eb')
    ax2.set_ylim(0, 105)
    ax2.axhline(y=95, color='#2563eb', linestyle=':', linewidth=1, alpha=0.5)

    # Also plot Q4 MAE on primary axis
    ax1.plot(q4_sizes, q4_maes, 'D-', color='#f59e0b', markersize=6,
             linewidth=1.5, label='4C-Q4 MAE', zorder=4)

    ax1.set_xlabel('Matrix Size (N×N)', fontsize=11)
    all_sizes = sorted(set(cont_sizes + q4_sizes))
    ax1.set_xticks(all_sizes)
    ax1.set_xticklabels([f'{s}×{s}' for s in all_sizes])
    ax1.set_title('Tier 2A: 4-bit Quantised Targets vs Continuous', fontsize=13)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='lower left')
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "4c_q4_scaling.png")
    plt.savefig(path, dpi=150)
    plt.close()
    log(f"Saved: {path}")

    # Overparam plot
    fig, ax = plt.subplots(figsize=(9, 6))
    vol_voxels = 128 ** 3
    q4_overparam = [vol_voxels / (s * s * 2) for s in q4_sizes]  # /2 for N=2 matrices

    ax.plot(q4_overparam, q4_accs, 'o-', color='#2563eb', markersize=8, linewidth=2)
    for op, acc, sz in zip(q4_overparam, q4_accs, q4_sizes):
        ax.annotate(f'{sz}×{sz}', (op, acc), textcoords="offset points",
                    xytext=(0, 12), ha='center', fontsize=9, color='#2563eb')

    ax.axhline(y=95, color='#9ca3af', linestyle=':', linewidth=1, alpha=0.7)
    ax.text(ax.get_xlim()[0] * 1.1 if ax.get_xlim()[0] > 0 else 10, 95.5,
            '95%', color='#9ca3af', fontsize=9)
    ax.set_xscale('log')
    ax.set_xlabel('Overparameterisation Ratio (voxels / total weights)', fontsize=11)
    ax.set_ylabel('4-bit Bucket Accuracy (%)', fontsize=11)
    ax.set_title('Tier 2A: 4-bit Accuracy vs Overparameterisation', fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "4c_q4_overparam.png")
    plt.savefig(path, dpi=150)
    plt.close()
    log(f"Saved: {path}")


def _plot_tier2b(results):
    """Plot ternary bucket accuracy vs matrix size."""
    fig, ax1 = plt.subplots(figsize=(9, 6))

    cont_sizes = [16, 32, 64, 128]
    cont_maes = [0.039311, 0.073927, 0.096134, 0.117108]
    ax1.plot(cont_sizes, cont_maes, 's--', color='#9ca3af', markersize=8,
             linewidth=2, label='4C continuous MAE', zorder=3)
    ax1.set_ylabel('MAE (continuous)', fontsize=11, color='#9ca3af')
    ax1.tick_params(axis='y', labelcolor='#9ca3af')
    ax1.set_ylim(0, 0.25)

    ax2 = ax1.twinx()
    qt_sizes = [r["matrix_size"] for r in results]
    qt_accs = [r["worst_acc"] * 100 for r in results]

    ax2.plot(qt_sizes, qt_accs, 'o-', color='#16a34a', markersize=8,
             linewidth=2, label='Ternary bucket accuracy', zorder=5)
    ax2.set_ylabel('Ternary Bucket Accuracy (%)', fontsize=11, color='#16a34a')
    ax2.tick_params(axis='y', labelcolor='#16a34a')
    ax2.set_ylim(0, 105)
    ax2.axhline(y=95, color='#16a34a', linestyle=':', linewidth=1, alpha=0.5)

    ax1.set_xlabel('Matrix Size (N×N)', fontsize=11)
    all_sizes = sorted(set(cont_sizes + qt_sizes))
    ax1.set_xticks(all_sizes)
    ax1.set_xticklabels([f'{s}×{s}' for s in all_sizes], rotation=45)
    ax1.set_title('Tier 2B: Ternary Quantised Targets vs Continuous', fontsize=13)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='lower left')
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "4c_qt_scaling.png")
    plt.savefig(path, dpi=150)
    plt.close()
    log(f"Saved: {path}")


def _plot_combined(q4_results, qt_results):
    """Combined figure: continuous MAE, 4-bit acc, ternary acc vs matrix size."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Continuous MAE as inverted "accuracy" concept (just plot raw MAE on secondary)
    cont_sizes = [16, 32, 64, 128]
    cont_maes = [0.039311, 0.073927, 0.096134, 0.117108]

    # Plot continuous as estimated 4-bit accuracy
    cont_4bit_est = [bucket_accuracy_analytical(m, QUANT_CONFIGS["4-bit"]["half_bucket"]) * 100
                     for m in cont_maes]
    cont_ternary_est = [bucket_accuracy_analytical(m, QUANT_CONFIGS["ternary"]["half_bucket"]) * 100
                        for m in cont_maes]

    ax.plot(cont_sizes, cont_4bit_est, 's--', color='#93c5fd', markersize=7,
            linewidth=1.5, label='Continuous → 4-bit (analytical)', alpha=0.7)
    ax.plot(cont_sizes, cont_ternary_est, 's--', color='#86efac', markersize=7,
            linewidth=1.5, label='Continuous → ternary (analytical)', alpha=0.7)

    if q4_results:
        q4_sizes = [r["matrix_size"] for r in q4_results]
        q4_accs = [r["worst_acc"] * 100 for r in q4_results]
        ax.plot(q4_sizes, q4_accs, 'o-', color='#2563eb', markersize=9,
                linewidth=2.5, label='4-bit targets (empirical)', zorder=5)

    if qt_results:
        qt_sizes = [r["matrix_size"] for r in qt_results]
        qt_accs = [r["worst_acc"] * 100 for r in qt_results]
        ax.plot(qt_sizes, qt_accs, 'D-', color='#16a34a', markersize=9,
                linewidth=2.5, label='Ternary targets (empirical)', zorder=5)

    ax.axhline(y=95, color='#9ca3af', linestyle=':', linewidth=1, alpha=0.7)
    ax.text(0.02, 0.62, '95%', transform=ax.transAxes, color='#9ca3af', fontsize=9)

    all_sizes = sorted(set(cont_sizes +
                           [r["matrix_size"] for r in (q4_results or [])] +
                           [r["matrix_size"] for r in (qt_results or [])]))
    ax.set_xticks(all_sizes)
    ax.set_xticklabels([f'{s}×{s}' for s in all_sizes], rotation=45)
    ax.set_xlabel('Matrix Size (N×N)', fontsize=11)
    ax.set_ylabel('Bucket Accuracy (%)', fontsize=11)
    ax.set_title('Quantised Precision Frontier: Continuous → 4-bit → Ternary', fontsize=13)
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "combined_scaling.png")
    plt.savefig(path, dpi=150)
    plt.close()
    log(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

def write_summary(tier1_results, q4_results, qt_results):
    """Write final SUMMARY.md."""
    path = os.path.join(RESULTS_DIR, "SUMMARY.md")
    with open(path, "w") as f:
        f.write("# Quantisation Experiments — Summary\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")

        # Tier 1
        f.write("## Tier 1: Existing Phase 4 Results Recast\n\n")
        if tier1_results:
            from collections import defaultdict
            grouped = defaultdict(dict)
            for r in tier1_results:
                key = (r["exp_id"], r["matrix_idx"])
                grouped[key][r["quant_level"]] = r

            f.write("| Experiment | Matrix | MAE | Method | Ternary | 2-bit | 3-bit | 4-bit |\n")
            f.write("|------------|--------|-----|--------|---------|-------|-------|-------|\n")
            for key in sorted(grouped.keys()):
                qd = grouped[key]
                any_r = next(iter(qd.values()))
                accs = {q: qd[q]["bucket_accuracy"] * 100 if q in qd else 0
                        for q in ["ternary", "2-bit", "3-bit", "4-bit"]}
                f.write(f"| {any_r['exp_id']} M{any_r['matrix_idx']} | {any_r['matrix_size']} | "
                        f"{any_r['mae']:.4f} | {any_r['method'][:1]} | "
                        f"{accs['ternary']:.1f}% | {accs['2-bit']:.1f}% | "
                        f"{accs['3-bit']:.1f}% | {accs['4-bit']:.1f}% |\n")
            f.write("\n")

        # Tier 2A
        f.write("## Tier 2A: 4-bit Quantised Targets (4C-Q4)\n\n")
        if q4_results:
            f.write("| Experiment | Matrix Size | Worst MAE | Worst 4-bit Acc | Time |\n")
            f.write("|------------|-------------|-----------|-----------------|------|\n")
            for r in q4_results:
                f.write(f"| {r['exp_id']} | {r['matrix_size']}×{r['matrix_size']} | "
                        f"{r['worst_mae']:.4f} | {r['worst_acc']*100:.1f}% | "
                        f"{r['total_time']/60:.0f}m |\n")
            f.write("\n")

            # Headline
            key_result = next((r for r in q4_results if r["matrix_size"] == 128), None)
            if key_result:
                f.write(f"**Headline:** 128×128 at 4-bit: {key_result['worst_acc']*100:.1f}% bucket accuracy "
                        f"(target was >95%). ")
                if key_result['worst_acc'] > 0.95:
                    f.write("**SUCCESS** — matrix size that failed continuous now works at 4-bit.\n\n")
                else:
                    f.write(f"Below 95% target.\n\n")
        else:
            f.write("No results (skipped or failed).\n\n")

        # Tier 2B
        f.write("## Tier 2B: Ternary Quantised Targets (4C-QT)\n\n")
        if qt_results:
            f.write("| Experiment | Matrix Size | Worst MAE | Worst Ternary Acc | Time |\n")
            f.write("|------------|-------------|-----------|-------------------|------|\n")
            for r in qt_results:
                f.write(f"| {r['exp_id']} | {r['matrix_size']}×{r['matrix_size']} | "
                        f"{r['worst_mae']:.4f} | {r['worst_acc']*100:.1f}% | "
                        f"{r['total_time']/60:.0f}m |\n")
            f.write("\n")

            key_512 = next((r for r in qt_results if r["matrix_size"] == 512), None)
            key_256 = next((r for r in qt_results if r["matrix_size"] == 256), None)
            if key_512:
                f.write(f"**Headline:** 512×512 ternary: {key_512['worst_acc']*100:.1f}% accuracy. ")
                if key_512['worst_acc'] > 0.80:
                    f.write("Remarkable — ternary weights at 512×512 in a 128³ volume.\n\n")
                else:
                    f.write("\n\n")
            elif key_256:
                f.write(f"**Headline:** 256×256 ternary: {key_256['worst_acc']*100:.1f}% accuracy.\n\n")
        else:
            f.write("No results (skipped or failed).\n\n")

        # Comparison
        f.write("## Frontier Comparison\n\n")
        f.write("| Matrix Size | Continuous MAE | 4-bit Acc (empirical) | Ternary Acc (empirical) |\n")
        f.write("|-------------|---------------|----------------------|------------------------|\n")
        cont_data = {16: 0.039, 32: 0.074, 64: 0.096, 128: 0.117}
        all_sizes = sorted(set(
            list(cont_data.keys()) +
            [r["matrix_size"] for r in (q4_results or [])] +
            [r["matrix_size"] for r in (qt_results or [])]
        ))
        for sz in all_sizes:
            cont = f"{cont_data.get(sz, float('nan')):.3f}" if sz in cont_data else "—"
            q4 = next((r for r in (q4_results or []) if r["matrix_size"] == sz), None)
            qt = next((r for r in (qt_results or []) if r["matrix_size"] == sz), None)
            q4_str = f"{q4['worst_acc']*100:.1f}%" if q4 else "—"
            qt_str = f"{qt['worst_acc']*100:.1f}%" if qt else "—"
            f.write(f"| {sz}×{sz} | {cont} | {q4_str} | {qt_str} |\n")

        f.write("\n## Figures\n\n")
        f.write("- `tier1_accuracy_vs_bitdepth.png` — Tier 1 analysis\n")
        f.write("- `4c_q4_scaling.png` — 4-bit accuracy vs matrix size\n")
        f.write("- `4c_q4_overparam.png` — 4-bit accuracy vs overparameterisation\n")
        f.write("- `4c_qt_scaling.png` — Ternary accuracy vs matrix size\n")
        f.write("- `combined_scaling.png` — Combined frontier comparison (Paper 1 figure candidate)\n")

    log(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    total_start = time.time()
    log("=" * 60)
    log("QUANTISATION EXPERIMENTS — STARTING")
    log(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name()}")
        log(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    log("=" * 60)

    # ── Tier 1 ──
    tier1_results = run_tier1()

    # ── Tier 2A ──
    q4_results, q4_time = run_tier2a(time_budget_s=5 * 3600)

    # ── Tier 2B (with gating based on 2A timing) ──
    skip_small = q4_time > 5 * 3600
    qt_results, qt_time = run_tier2b(time_budget_s=4 * 3600, skip_small=skip_small)

    # ── Combined plot ──
    _plot_combined(q4_results, qt_results)

    # ── Summary ──
    write_summary(tier1_results, q4_results, qt_results)

    total_time = time.time() - total_start
    log(f"\n{'='*60}")
    log(f"ALL EXPERIMENTS COMPLETE in {total_time/3600:.1f}h")
    log(f"{'='*60}")


if __name__ == "__main__":
    main()
