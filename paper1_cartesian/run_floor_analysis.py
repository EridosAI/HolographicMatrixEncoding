"""
Floor Analysis + Non-Cubic Volume Experiments.

Groups:
  1. Encoding Ceiling (N=1, no continual updates)
  2. Multi-Matrix Interaction (N=1..8, encoding only)
  3. Error Distribution Analysis (on saved checkpoints from G1/G2)
  4. Non-Cubic Volumes (aspect ratio sweep + large matrix moonshots)

Usage:
  python run_floor_analysis.py
"""

import torch
import torch.nn.functional as F
import math
import time
import os
import sys
import json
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
    DEFAULT_UPDATE_LR, DEFAULT_UPDATE_MAX_ITER, DEFAULT_UPDATE_PATIENCE,
    DEFAULT_UPDATE_CONVERGENCE_MAE, DEFAULT_UPDATE_ALPHA, DEFAULT_UPDATE_BETA,
)

# ── Output directory ─────────────────────────────────────────────────────────
RESULTS_DIR = "results/floor_analysis"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_PATH = os.path.join(RESULTS_DIR, "research_log.md")


def log(msg: str, also_print: bool = True):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    if also_print:
        print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def fringe_resolution(angle_rad: float, voxel_size: float = VOXEL_SIZE) -> float:
    """Compute fringe sampling S = lateral_period / pixel_pitch."""
    if abs(angle_rad) < 1e-12:
        return float("inf")
    lateral_period = WAVELENGTH / (N0 * abs(math.sin(angle_rad)))
    return lateral_period / voxel_size


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 1: Encoding Ceiling (N=1, no continual updates)
# ═══════════════════════════════════════════════════════════════════════════

def run_group1():
    log("=" * 60)
    log("GROUP 1: Encoding Ceiling (N=1, no continual updates)")
    log("=" * 60)

    experiments = [
        {"exp_id": "FL-1A", "matrix_size": 16,  "volume": (128, 128, 128), "max_iter": 3000, "seeds": [42, 43, 44]},
        {"exp_id": "FL-1B", "matrix_size": 32,  "volume": (128, 128, 128), "max_iter": 3000, "seeds": [42, 43, 44]},
        {"exp_id": "FL-1C", "matrix_size": 64,  "volume": (128, 128, 128), "max_iter": 3000, "seeds": [42, 43, 44]},
        {"exp_id": "FL-1D", "matrix_size": 128, "volume": (128, 128, 128), "max_iter": 3000, "seeds": [42, 43, 44]},
        {"exp_id": "FL-1E", "matrix_size": 32,  "volume": (128, 128, 128), "max_iter": 10000, "seeds": [42]},
    ]

    results = []
    checkpoints = {}  # {exp_id_seed: checkpoint_dict}

    for exp in experiments:
        for seed in exp["seeds"]:
            eid = f"{exp['exp_id']}_s{seed}"
            log(f"\n--- {eid}: {exp['matrix_size']}x{exp['matrix_size']} in "
                f"{exp['volume'][0]}x{exp['volume'][1]}x{exp['volume'][2]}, "
                f"max_iter={exp['max_iter']} ---")

            t0 = time.time()
            torch.manual_seed(seed)
            rows = cols = exp["matrix_size"]
            nx, ny, nz = exp["volume"]

            W_target = torch.rand(rows, cols) * 2 - 1

            volume = create_volume(nx, ny, nz)
            bias, scale = create_readout_params()

            # Single-matrix encoding (on-axis, angle=0)
            opt = torch.optim.Adam([
                {"params": [volume], "lr": DEFAULT_ENCODE_LR},
                {"params": [bias, scale], "lr": DEFAULT_ENCODE_LR * 10},
            ])

            W_target_dev = W_target.to(DEVICE)
            best_mae = float("inf")
            best_state = None
            no_improve = 0
            converged_step = None
            loss_curve = []

            for step in range(exp["max_iter"]):
                opt.zero_grad()
                E_out = bpm_forward(volume)
                W_rec = readout_weights(E_out, bias, scale, rows=rows, cols=cols)
                loss = F.mse_loss(W_rec, W_target_dev)
                loss.backward()
                opt.step()

                with torch.no_grad():
                    volume.clamp_(N0 - DEFAULT_DN_MAX, N0 + DEFAULT_DN_MAX)
                    mae = (W_rec - W_target_dev).abs().mean().item()

                loss_curve.append(loss.item())

                if mae < best_mae:
                    best_mae = mae
                    best_state = (volume.detach().clone(), bias.detach().clone(),
                                  scale.detach().clone(), W_rec.detach().clone())
                    no_improve = 0
                else:
                    no_improve += 1

                if step % 500 == 0:
                    log(f"  step {step:5d} | MAE: {mae:.6f} | loss: {loss.item():.6f}")

                if mae < 0.005:
                    converged_step = step
                    log(f"  converged at step {step} with MAE {mae:.6f}")
                    break

                if no_improve >= DEFAULT_ENCODE_PATIENCE:
                    log(f"  early stop at step {step} (best MAE {best_mae:.6f})")
                    break

            elapsed = time.time() - t0

            # Use best state
            if best_state:
                vol_best, bias_best, scale_best, W_readout = best_state
            else:
                with torch.no_grad():
                    E_out = bpm_forward(volume)
                    W_readout = readout_weights(E_out, bias, scale, rows=rows, cols=cols)
                vol_best, bias_best, scale_best = volume, bias, scale

            # Recompute W_readout from best volume for accuracy
            with torch.no_grad():
                E_out = bpm_forward(vol_best)
                W_readout = readout_weights(E_out, bias_best, scale_best, rows=rows, cols=cols)
                final_mae = (W_readout - W_target_dev).abs().mean().item()

            log(f"  FINAL: MAE={final_mae:.6f}, time={elapsed:.1f}s, "
                f"converged={'step '+str(converged_step) if converged_step else 'no'}")

            row = {
                "exp_id": exp["exp_id"],
                "seed": seed,
                "matrix_size": exp["matrix_size"],
                "volume": f"{nx}x{ny}x{nz}",
                "max_iter": exp["max_iter"],
                "final_mae": final_mae,
                "final_loss": loss_curve[-1] if loss_curve else None,
                "converged_step": converged_step,
                "total_steps": len(loss_curve),
                "wall_time_s": elapsed,
            }
            results.append(row)

            # Save checkpoint for Group 3
            ckpt = {
                "exp_id": eid,
                "volume": vol_best.cpu(),
                "W_intended": W_target.cpu(),
                "W_readout": W_readout.cpu(),
                "bias": bias_best.cpu(),
                "scale": scale_best.cpu(),
                "matrix_size": exp["matrix_size"],
                "nx": nx, "ny": ny, "nz": nz,
                "final_mae": final_mae,
            }
            ckpt_path = os.path.join(RESULTS_DIR, f"{eid}_checkpoint.pt")
            torch.save(ckpt, ckpt_path)
            checkpoints[eid] = ckpt

            # Free GPU memory
            del volume, vol_best, bias, scale, bias_best, scale_best, W_readout
            torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group1_encoding_ceiling.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"\nGroup 1 results saved to {csv_path}")

    return results, checkpoints


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 2: Multi-Matrix Interaction
# ═══════════════════════════════════════════════════════════════════════════

def run_group2():
    log("\n" + "=" * 60)
    log("GROUP 2: Multi-Matrix Interaction (encoding only)")
    log("=" * 60)

    experiments = [
        {"exp_id": "FL-2A", "N": 1, "matrix_size": 32, "volume": (128, 128, 128), "max_iter": 750},
        {"exp_id": "FL-2B", "N": 2, "matrix_size": 32, "volume": (128, 128, 128), "max_iter": 750},
        {"exp_id": "FL-2C", "N": 4, "matrix_size": 32, "volume": (128, 128, 128), "max_iter": 750},
        {"exp_id": "FL-2D", "N": 8, "matrix_size": 32, "volume": (128, 128, 128), "max_iter": 750},
        {"exp_id": "FL-2E", "N": 1, "matrix_size": 32, "volume": (128, 128, 128), "max_iter": 3000},
    ]

    results = []
    checkpoints = {}

    for exp in experiments:
        eid = exp["exp_id"]
        N = exp["N"]
        rows = cols = exp["matrix_size"]
        nx, ny, nz = exp["volume"]

        log(f"\n--- {eid}: N={N}, {rows}x{cols}, max_iter={exp['max_iter']} ---")
        t0 = time.time()

        torch.manual_seed(42)
        W_targets = [torch.rand(rows, cols) * 2 - 1 for _ in range(N)]

        volume = create_volume(nx, ny, nz)
        angles = compute_angles(N, DEFAULT_SPACING_DEG)
        biases = []
        scales_list = []
        for _ in range(N):
            b, s = create_readout_params()
            biases.append(b)
            scales_list.append(s)

        # Use the joint encoder with custom max_iter
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_targets, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR,
            max_iter=exp["max_iter"],
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=True,
        )

        # Measure per-matrix MAE
        per_matrix_mae = []
        W_readouts = []
        with torch.no_grad():
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                mae = (W_rec - W_targets[i].to(DEVICE)).abs().mean().item()
                per_matrix_mae.append(mae)
                W_readouts.append(W_rec.cpu())
                angle_deg = math.degrees(angles[i])
                S = fringe_resolution(angles[i])
                log(f"  Matrix {i} (angle={angle_deg:.1f}°, S={S:.1f}): MAE={mae:.6f}")

        elapsed = time.time() - t0

        row = {
            "exp_id": eid,
            "N": N,
            "matrix_size": exp["matrix_size"],
            "volume": f"{nx}x{ny}x{nz}",
            "max_iter": exp["max_iter"],
            "worst_mae": max(per_matrix_mae),
            "mean_mae": sum(per_matrix_mae) / len(per_matrix_mae),
            "per_matrix_mae": str(per_matrix_mae),
            "wall_time_s": elapsed,
        }
        results.append(row)

        # Save checkpoint
        ckpt = {
            "exp_id": eid,
            "volume": volume.detach().cpu(),
            "W_intendeds": [W.cpu() for W in W_targets],
            "W_readouts": W_readouts,
            "biases": [b.cpu() for b in biases],
            "scales": [s.cpu() for s in scales_list],
            "angles": angles,
            "per_matrix_mae": per_matrix_mae,
            "N": N,
            "matrix_size": exp["matrix_size"],
            "nx": nx, "ny": ny, "nz": nz,
        }
        ckpt_path = os.path.join(RESULTS_DIR, f"{eid}_checkpoint.pt")
        torch.save(ckpt, ckpt_path)
        checkpoints[eid] = ckpt

        del volume
        torch.cuda.empty_cache()

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "group2_multi_matrix.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log(f"\nGroup 2 results saved to {csv_path}")

    return results, checkpoints


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 3: Error Distribution Analysis
# ═══════════════════════════════════════════════════════════════════════════

def run_group3(g1_checkpoints: dict, g2_checkpoints: dict):
    log("\n" + "=" * 60)
    log("GROUP 3: Error Distribution Analysis")
    log("=" * 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    findings = []

    # ── Analysis 1: Error histogram ──────────────────────────────────────
    log("\n  Analysis 1: Error histogram")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    plot_idx = 0

    # Use G1 checkpoints (one per matrix size, seed=42)
    for eid in ["FL-1A_s42", "FL-1B_s42", "FL-1C_s42", "FL-1D_s42"]:
        if eid not in g1_checkpoints:
            continue
        ckpt = g1_checkpoints[eid]
        error = (ckpt["W_readout"] - ckpt["W_intended"]).numpy().flatten()
        ax = axes[plot_idx]
        ax.hist(error, bins=50, density=True, alpha=0.7, color="steelblue")
        ax.set_title(f"{ckpt['matrix_size']}×{ckpt['matrix_size']} (MAE={ckpt['final_mae']:.4f})")
        ax.set_xlabel("Error (W_readout - W_intended)")
        ax.set_ylabel("Density")
        ax.axvline(0, color="red", linestyle="--", alpha=0.5)

        # Stats
        std = np.std(error)
        kurt = float(np.mean((error / (std + 1e-10))**4) - 3)  # excess kurtosis
        findings.append(f"{ckpt['matrix_size']}×{ckpt['matrix_size']}: std={std:.4f}, "
                       f"kurtosis={kurt:.2f}, range=[{error.min():.3f}, {error.max():.3f}]")
        plot_idx += 1

    # Add G2 multi-matrix (FL-2D N=8, matrix 0 and last)
    if "FL-2D" in g2_checkpoints:
        ckpt = g2_checkpoints["FL-2D"]
        for mi in [0, len(ckpt["W_readouts"]) - 1]:
            if plot_idx >= len(axes):
                break
            error = (ckpt["W_readouts"][mi] - ckpt["W_intendeds"][mi]).numpy().flatten()
            ax = axes[plot_idx]
            ax.hist(error, bins=50, density=True, alpha=0.7, color="coral")
            angle_deg = math.degrees(ckpt["angles"][mi])
            ax.set_title(f"N={ckpt['N']} M{mi} ({angle_deg:.1f}°, MAE={np.mean(np.abs(error)):.4f})")
            ax.set_xlabel("Error")
            ax.set_ylabel("Density")
            ax.axvline(0, color="red", linestyle="--", alpha=0.5)
            plot_idx += 1

    for i in range(plot_idx, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "error_histogram.png"), dpi=150)
    plt.close(fig)
    log("  Saved error_histogram.png")

    # ── Analysis 2: Error vs weight magnitude ────────────────────────────
    log("  Analysis 2: Error vs weight magnitude")
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for idx, eid in enumerate(["FL-1A_s42", "FL-1B_s42", "FL-1C_s42", "FL-1D_s42"]):
        if eid not in g1_checkpoints:
            continue
        ckpt = g1_checkpoints[eid]
        W_int = ckpt["W_intended"].numpy().flatten()
        error = np.abs((ckpt["W_readout"] - ckpt["W_intended"]).numpy().flatten())
        ax = axes[idx]
        ax.scatter(np.abs(W_int), error, alpha=0.3, s=5, color="steelblue")
        ax.set_xlabel("|W_intended|")
        ax.set_ylabel("|error|")
        ax.set_title(f"{ckpt['matrix_size']}×{ckpt['matrix_size']}")

        # Correlation
        corr = np.corrcoef(np.abs(W_int), error)[0, 1]
        ax.text(0.05, 0.95, f"r={corr:.3f}", transform=ax.transAxes, va="top")
        findings.append(f"  |error| vs |W_intended| correlation ({ckpt['matrix_size']}×{ckpt['matrix_size']}): r={corr:.3f}")

    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "error_vs_magnitude.png"), dpi=150)
    plt.close(fig)
    log("  Saved error_vs_magnitude.png")

    # ── Analysis 3: Spatial error heatmap ────────────────────────────────
    log("  Analysis 3: Spatial error heatmap")
    g1_eids = [eid for eid in ["FL-1A_s42", "FL-1B_s42", "FL-1C_s42", "FL-1D_s42"]
               if eid in g1_checkpoints]
    n_plots = len(g1_eids)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]
    for idx, eid in enumerate(g1_eids):
        ckpt = g1_checkpoints[eid]
        error_map = (ckpt["W_readout"] - ckpt["W_intended"]).abs().numpy()
        ax = axes[idx]
        im = ax.imshow(error_map, cmap="hot", interpolation="nearest")
        ax.set_title(f"{ckpt['matrix_size']}×{ckpt['matrix_size']} |error|")
        plt.colorbar(im, ax=ax, fraction=0.046)

        # Edge vs centre analysis
        rows, cols = error_map.shape
        if rows >= 4 and cols >= 4:
            border = np.concatenate([
                error_map[0, :], error_map[-1, :],
                error_map[1:-1, 0], error_map[1:-1, -1]
            ])
            centre = error_map[rows//4:3*rows//4, cols//4:3*cols//4].flatten()
            findings.append(f"  {ckpt['matrix_size']}×{ckpt['matrix_size']} spatial: "
                          f"border_mean={border.mean():.4f}, centre_mean={centre.mean():.4f}, "
                          f"ratio={border.mean()/(centre.mean()+1e-10):.2f}")

    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "error_heatmap.png"), dpi=150)
    plt.close(fig)
    log("  Saved error_heatmap.png")

    # ── Analysis 4: Error vs angle (multi-matrix) ────────────────────────
    log("  Analysis 4: Error vs angle")
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    has_data = False
    for eid in ["FL-2B", "FL-2C", "FL-2D"]:
        if eid not in g2_checkpoints:
            continue
        ckpt = g2_checkpoints[eid]
        angle_degs = [math.degrees(a) for a in ckpt["angles"]]
        maes = ckpt["per_matrix_mae"]
        ax.plot(angle_degs, maes, "o-", label=f"N={ckpt['N']}", markersize=8)
        has_data = True
        findings.append(f"  N={ckpt['N']} MAE vs angle: " +
                       ", ".join(f"{a:.1f}°={m:.4f}" for a, m in zip(angle_degs, maes)))

    if has_data:
        ax.set_xlabel("Beam angle (degrees)")
        ax.set_ylabel("Per-matrix MAE")
        ax.set_title("Encoding MAE vs Beam Angle")
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(RESULTS_DIR, "error_vs_angle.png"), dpi=150)
    plt.close(fig)
    log("  Saved error_vs_angle.png")

    # ── Analysis 5: Autocorrelation of error ─────────────────────────────
    log("  Analysis 5: Error autocorrelation")
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for idx, eid in enumerate(["FL-1A_s42", "FL-1B_s42", "FL-1C_s42", "FL-1D_s42"]):
        if eid not in g1_checkpoints:
            continue
        ckpt = g1_checkpoints[eid]
        error_2d = (ckpt["W_readout"] - ckpt["W_intended"]).numpy()
        rows, cols = error_2d.shape

        # 2D autocorrelation via FFT
        err_centered = error_2d - error_2d.mean()
        fft_err = np.fft.fft2(err_centered)
        autocorr = np.real(np.fft.ifft2(fft_err * np.conj(fft_err)))
        autocorr = autocorr / autocorr[0, 0]  # normalise

        # Show central region
        ax = axes[idx]
        shift_ac = np.fft.fftshift(autocorr)
        extent = rows // 2
        centre = shift_ac[rows//2 - min(extent,8):rows//2 + min(extent,8),
                          cols//2 - min(extent,8):cols//2 + min(extent,8)]
        im = ax.imshow(centre, cmap="RdBu_r", vmin=-0.3, vmax=1.0, interpolation="nearest")
        ax.set_title(f"{ckpt['matrix_size']}×{ckpt['matrix_size']} autocorr")
        plt.colorbar(im, ax=ax, fraction=0.046)

        # First-neighbour autocorrelation
        if rows > 1 and cols > 1:
            r_horiz = autocorr[0, 1]
            r_vert = autocorr[1, 0]
            findings.append(f"  {ckpt['matrix_size']}×{ckpt['matrix_size']} autocorr: "
                          f"r_horiz={r_horiz:.3f}, r_vert={r_vert:.3f}")

    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "error_autocorrelation.png"), dpi=150)
    plt.close(fig)
    log("  Saved error_autocorrelation.png")

    # ── Write summary ────────────────────────────────────────────────────
    summary_path = os.path.join(RESULTS_DIR, "group3_error_analysis.md")
    with open(summary_path, "w") as f:
        f.write("# Group 3: Error Distribution Analysis\n\n")
        for finding in findings:
            f.write(f"- {finding}\n")
    log(f"  Saved {summary_path}")

    return findings


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP 4: Non-Cubic Volumes
# ═══════════════════════════════════════════════════════════════════════════

def run_group4(time_budget_s: float = 5 * 3600):
    log("\n" + "=" * 60)
    log("GROUP 4: Non-Cubic Volumes")
    log("=" * 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Core aspect ratio sweep (32×32 matrix, N=2, 50 rounds)
    core_experiments = [
        {"exp_id": "FL-4A", "volume": (256, 256, 32),  "matrix_size": 32, "N": 2, "num_rounds": 50},
        {"exp_id": "FL-4B", "volume": (192, 192, 64),  "matrix_size": 32, "N": 2, "num_rounds": 50},
        {"exp_id": "FL-4C", "volume": (128, 128, 128), "matrix_size": 32, "N": 2, "num_rounds": 50},
        {"exp_id": "FL-4D", "volume": (96, 96, 256),   "matrix_size": 32, "N": 2, "num_rounds": 50},
        {"exp_id": "FL-4E", "volume": (64, 64, 512),   "matrix_size": 32, "N": 2, "num_rounds": 50},
    ]

    # Bonus large-matrix experiments
    bonus_experiments = [
        {"exp_id": "FL-4F", "volume": (256, 256, 32), "matrix_size": 128, "N": 2, "num_rounds": 50},
        {"exp_id": "FL-4G", "volume": (256, 256, 32), "matrix_size": 128, "N": 2, "num_rounds": 50, "ternary": True},
        {"exp_id": "FL-4H", "volume": (256, 256, 32), "matrix_size": 256, "N": 2, "num_rounds": 50, "ternary": True},
    ]

    all_results = []
    t_group_start = time.time()

    def remaining():
        return time_budget_s - (time.time() - t_group_start)

    def run_single_g4(exp):
        """Run one Group 4 experiment (encoding + continual updates)."""
        eid = exp["exp_id"]
        nx, ny, nz = exp["volume"]
        rows = cols = exp["matrix_size"]
        N = exp["N"]
        num_rounds = exp["num_rounds"]
        ternary = exp.get("ternary", False)
        k = 5  # weights per update

        # Check fringe resolution
        angles = compute_angles(N, DEFAULT_SPACING_DEG)
        for i, a in enumerate(angles):
            S = fringe_resolution(a)
            if S < 2.0 and abs(a) > 1e-12:
                log(f"  WARNING: {eid} angle {math.degrees(a):.1f}° has fringe S={S:.1f} < 2 (Nyquist)")
            elif abs(a) > 1e-12:
                log(f"  Angle {math.degrees(a):.1f}°: S={S:.1f}")

        log(f"\n--- {eid}: {rows}x{cols} matrix, {nx}x{ny}x{nz} volume, N={N}, "
            f"{'ternary' if ternary else 'continuous'}, {num_rounds} rounds ---")

        t0 = time.time()
        torch.manual_seed(42)

        # Generate target matrices
        if ternary:
            W_inits = []
            for _ in range(N):
                W = torch.randint(0, 3, (rows, cols)).float() - 1.0  # {-1, 0, 1}
                W_inits.append(W)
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
        log(f"  Encoding...")
        encode_t0 = time.time()
        volume, biases, scales_list = encode_matrices_jointly(
            volume, W_inits, angles, biases, scales_list,
            rows, cols, DEFAULT_DN_MAX,
            lr=DEFAULT_ENCODE_LR,
            max_iter=750,
            patience=DEFAULT_ENCODE_PATIENCE,
            convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
            verbose=False,
        )
        encode_time = time.time() - encode_t0
        log(f"  Encoding done in {encode_time:.1f}s")

        # Initial MAE
        init_maes = []
        with torch.no_grad():
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                mae = (W_rec - W_inits[i].to(DEVICE)).abs().mean().item()
                init_maes.append(mae)
                log(f"  Matrix {i} init MAE: {mae:.6f}")

        # Generate update schedule
        all_positions = [(r, c) for r in range(rows) for c in range(cols)]
        torch.manual_seed(42 + 1000)
        rounds_data = []
        for _ in range(num_rounds):
            round_updates = []
            for _ in range(N):
                perm = torch.randperm(len(all_positions))[:k]
                changed = [all_positions[p] for p in perm]
                if ternary:
                    new_vals = (torch.randint(0, 3, (k,)).float() - 1.0)
                else:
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
                    max_iter=750)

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

            # Safety: if a single round takes > 90 min, bail
            if rt > 5400:
                log(f"  ABORT: round took {rt:.0f}s (>90 min)")
                break

        elapsed = time.time() - t0
        final_maes = [cum_mae_history[i][-1] if cum_mae_history[i] else init_maes[i] for i in range(N)]
        worst_mae = max(final_maes)
        mean_mae = sum(final_maes) / N

        # Ternary bucket accuracy
        bucket_acc = None
        if ternary:
            with torch.no_grad():
                accs = []
                for i in range(N):
                    W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                    # Bucket: round to nearest {-1, 0, 1}
                    W_bucket = torch.round(W_rec).clamp(-1, 1)
                    acc = (W_bucket == W_intendeds[i]).float().mean().item()
                    accs.append(acc)
                bucket_acc = min(accs)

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
            "init_maes": init_maes,
            "final_maes": final_maes,
            "round_times": round_times,
            "nx": nx, "ny": ny, "nz": nz,
            "matrix_size": exp["matrix_size"],
            "ternary": ternary,
            "bucket_acc": bucket_acc,
        }
        ckpt_path = os.path.join(RESULTS_DIR, f"{eid}_checkpoint.pt")
        torch.save(ckpt, ckpt_path)

        log(f"  FINAL: worst_mae={worst_mae:.6f}, mean_mae={mean_mae:.6f}, "
            f"time={elapsed:.1f}s" + (f", ternary_acc={bucket_acc:.4f}" if bucket_acc else ""))

        del volume
        torch.cuda.empty_cache()

        return {
            "exp_id": eid,
            "volume": f"{nx}x{ny}x{nz}",
            "matrix_size": exp["matrix_size"],
            "N": N,
            "ternary": ternary,
            "num_rounds": len(cum_mae_history[0]) if cum_mae_history[0] else 0,
            "worst_mae": worst_mae,
            "mean_mae": mean_mae,
            "init_worst_mae": max(init_maes),
            "bucket_acc": bucket_acc,
            "wall_time_s": elapsed,
            "avg_round_time_s": sum(round_times) / len(round_times) if round_times else 0,
            "aspect_ratio": nz / nx,
            "total_voxels": nx * ny * nz,
            "pixels_per_weight": (nx // exp["matrix_size"]) * (ny // exp["matrix_size"]),
        }

    # Run core experiments
    for exp in core_experiments:
        if remaining() < 300:
            log(f"  SKIP {exp['exp_id']}: <5 min remaining")
            continue

        # Skip FL-4E if tight on time (lowest priority in core)
        if exp["exp_id"] == "FL-4E" and remaining() < 3600:
            log(f"  SKIP FL-4E: <1h remaining, lowest priority")
            continue

        try:
            result = run_single_g4(exp)
            all_results.append(result)

            # If any experiment takes > 90 min, skip remaining core
            if result["wall_time_s"] > 5400:
                log(f"  {exp['exp_id']} took {result['wall_time_s']:.0f}s (>90 min), skipping remaining")
                break
        except Exception as e:
            log(f"  ERROR in {exp['exp_id']}: {e}")
            traceback.print_exc()

    # Run bonus experiments if time permits
    for exp in bonus_experiments:
        if remaining() < 1800:
            log(f"  SKIP {exp['exp_id']}: <30 min remaining")
            continue

        # FL-4H is lowest priority
        if exp["exp_id"] == "FL-4H" and remaining() < 3600:
            log(f"  SKIP FL-4H: <1h remaining, lowest priority moonshot")
            continue

        try:
            result = run_single_g4(exp)
            all_results.append(result)

            if result["wall_time_s"] > 5400:
                log(f"  {exp['exp_id']} took {result['wall_time_s']:.0f}s, skipping remaining bonus")
                break
        except Exception as e:
            log(f"  ERROR in {exp['exp_id']}: {e}")
            traceback.print_exc()

    # Write CSV
    if all_results:
        csv_path = os.path.join(RESULTS_DIR, "group4_noncubic.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        log(f"\nGroup 4 results saved to {csv_path}")

        # ── Figures ──────────────────────────────────────────────────────
        # Aspect ratio sweep (core experiments only)
        core_results = [r for r in all_results if r["exp_id"] in
                       ["FL-4A", "FL-4B", "FL-4C", "FL-4D", "FL-4E"]]
        if len(core_results) >= 2:
            fig, ax = plt.subplots(1, 1, figsize=(8, 5))
            aspects = [r["aspect_ratio"] for r in core_results]
            maes = [r["worst_mae"] for r in core_results]
            labels = [r["volume"] for r in core_results]
            ax.plot(aspects, maes, "o-", color="steelblue", markersize=10)
            for i, lbl in enumerate(labels):
                ax.annotate(lbl, (aspects[i], maes[i]), textcoords="offset points",
                           xytext=(5, 10), fontsize=8)
            ax.set_xlabel("Aspect Ratio (NZ / NX)")
            ax.set_ylabel("Worst MAE (after 50 rounds)")
            ax.set_title("Non-Cubic Volume: MAE vs Aspect Ratio (32×32, N=2)")
            ax.set_xscale("log")
            ax.grid(True, alpha=0.3)
            fig.savefig(os.path.join(RESULTS_DIR, "noncubic_aspect_ratio.png"), dpi=150)
            plt.close(fig)
            log("  Saved noncubic_aspect_ratio.png")

            # Depth vs accuracy
            fig, ax = plt.subplots(1, 1, figsize=(8, 5))
            depths = [int(r["volume"].split("x")[2]) for r in core_results]
            ax.plot(depths, maes, "s-", color="coral", markersize=10)
            for i, lbl in enumerate(labels):
                ax.annotate(lbl, (depths[i], maes[i]), textcoords="offset points",
                           xytext=(5, 10), fontsize=8)
            ax.set_xlabel("Propagation Depth (NZ)")
            ax.set_ylabel("Worst MAE")
            ax.set_title("MAE vs Propagation Depth (constant ~2M voxels)")
            ax.set_xscale("log")
            ax.grid(True, alpha=0.3)
            fig.savefig(os.path.join(RESULTS_DIR, "noncubic_depth_vs_accuracy.png"), dpi=150)
            plt.close(fig)
            log("  Saved noncubic_depth_vs_accuracy.png")

    return all_results


# ═══════════════════════════════════════════════════════════════════════════
#  SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

def write_summary(g1_results, g2_results, g3_findings, g4_results):
    log("\n" + "=" * 60)
    log("Writing SUMMARY.md")
    log("=" * 60)

    lines = ["# Floor Analysis — Summary\n"]
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

    # Group 1
    lines.append("## Group 1: Encoding Ceiling (N=1)\n")
    lines.append("| exp_id | matrix | max_iter | MAE (mean±std across seeds) | best MAE |")
    lines.append("|--------|--------|----------|---------------------------|----------|")

    from collections import defaultdict
    g1_by_exp = defaultdict(list)
    for r in g1_results:
        g1_by_exp[r["exp_id"]].append(r)

    for eid in ["FL-1A", "FL-1B", "FL-1C", "FL-1D", "FL-1E"]:
        if eid not in g1_by_exp:
            continue
        runs = g1_by_exp[eid]
        maes = [r["final_mae"] for r in runs]
        mean_m = sum(maes) / len(maes)
        std_m = (sum((m - mean_m)**2 for m in maes) / len(maes)) ** 0.5 if len(maes) > 1 else 0
        best = min(maes)
        lines.append(f"| {eid} | {runs[0]['matrix_size']}×{runs[0]['matrix_size']} | "
                    f"{runs[0]['max_iter']} | {mean_m:.6f} ± {std_m:.6f} | {best:.6f} |")

    # Key interpretation
    g1b_maes = [r["final_mae"] for r in g1_results if r["exp_id"] == "FL-1B"]
    g1e_maes = [r["final_mae"] for r in g1_results if r["exp_id"] == "FL-1E"]
    if g1b_maes:
        n1_32_mae = min(g1b_maes)
        lines.append(f"\n**Key finding:** N=1 encoding at 32×32 achieves MAE = {n1_32_mae:.6f}. "
                    f"{'This is well below the ~0.07 multi-matrix floor → floor comes from multi-matrix interaction.' if n1_32_mae < 0.03 else 'This is near the multi-matrix floor → the encoding itself is the bottleneck.'}")
    if g1b_maes and g1e_maes:
        lines.append(f"\n**FL-1E (10k iter):** MAE = {g1e_maes[0]:.6f} vs FL-1B (3k iter): {min(g1b_maes):.6f}. "
                    f"{'More iterations help — encoding has not converged.' if g1e_maes[0] < min(g1b_maes) - 0.005 else 'Minimal improvement — encoding has converged at 3000 iterations.'}")

    # Group 2
    lines.append("\n## Group 2: Multi-Matrix Interaction\n")
    lines.append("| exp_id | N | max_iter | worst MAE | mean MAE | per-matrix MAE |")
    lines.append("|--------|---|----------|-----------|----------|----------------|")
    for r in g2_results:
        lines.append(f"| {r['exp_id']} | {r['N']} | {r['max_iter']} | "
                    f"{r['worst_mae']:.6f} | {r['mean_mae']:.6f} | {r['per_matrix_mae']} |")

    # Group 3
    lines.append("\n## Group 3: Error Distribution Analysis\n")
    for f in g3_findings:
        lines.append(f"- {f}")

    # Group 4
    if g4_results:
        lines.append("\n## Group 4: Non-Cubic Volumes\n")
        lines.append("| exp_id | volume | matrix | N | ternary | worst MAE | bucket_acc | pixels/weight | time |")
        lines.append("|--------|--------|--------|---|---------|-----------|------------|---------------|------|")
        for r in g4_results:
            acc_str = f"{r['bucket_acc']:.4f}" if r.get("bucket_acc") else "—"
            lines.append(f"| {r['exp_id']} | {r['volume']} | {r['matrix_size']}×{r['matrix_size']} | "
                        f"{r['N']} | {'Y' if r['ternary'] else 'N'} | {r['worst_mae']:.6f} | "
                        f"{acc_str} | {r['pixels_per_weight']} | {r['wall_time_s']:.0f}s |")

        # Key interpretation
        core_g4 = [r for r in g4_results if r["exp_id"] in ["FL-4A", "FL-4B", "FL-4C"]]
        if len(core_g4) >= 2:
            best = min(core_g4, key=lambda x: x["worst_mae"])
            cubic = [r for r in core_g4 if r["exp_id"] == "FL-4C"]
            if cubic:
                lines.append(f"\n**Key finding:** Best aspect ratio is {best['volume']} "
                            f"(MAE={best['worst_mae']:.6f}) vs cubic {cubic[0]['volume']} "
                            f"(MAE={cubic[0]['worst_mae']:.6f}). "
                            f"{'Wide+shallow wins — spatial resolution matters more than propagation depth.' if best['exp_id'] == 'FL-4A' else ''}"
                            f"{'Cubic is optimal or close.' if best['exp_id'] == 'FL-4C' else ''}")

    summary_path = os.path.join(RESULTS_DIR, "SUMMARY.md")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"SUMMARY written to {summary_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    t_total_start = time.time()
    log("Floor Analysis + Non-Cubic Volume Experiments")
    log(f"Device: {DEVICE}")
    log(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name()}")
        torch.cuda.reset_peak_memory_stats()

    g1_results, g1_ckpts = [], {}
    g2_results, g2_ckpts = [], {}
    g3_findings = []
    g4_results = []

    # ── Group 1 ──────────────────────────────────────────────────────────
    try:
        g1_results, g1_ckpts = run_group1()
        log(f"\nGroup 1 complete. Elapsed: {(time.time()-t_total_start)/60:.1f} min")
    except Exception as e:
        log(f"GROUP 1 FAILED: {e}")
        traceback.print_exc()

    # ── Group 2 ──────────────────────────────────────────────────────────
    try:
        g2_results, g2_ckpts = run_group2()
        log(f"\nGroup 2 complete. Elapsed: {(time.time()-t_total_start)/60:.1f} min")
    except Exception as e:
        log(f"GROUP 2 FAILED: {e}")
        traceback.print_exc()

    # ── Group 3 ──────────────────────────────────────────────────────────
    try:
        g3_findings = run_group3(g1_ckpts, g2_ckpts)
        log(f"\nGroup 3 complete. Elapsed: {(time.time()-t_total_start)/60:.1f} min")
    except Exception as e:
        log(f"GROUP 3 FAILED: {e}")
        traceback.print_exc()

    # Git commit after Groups 1-3
    try:
        os.system('cd "$(dirname "$0")" && git add results/floor_analysis/ && '
                  'git commit -m "Floor analysis Groups 1-3 results" 2>/dev/null')
    except:
        pass

    # ── Group 4 ──────────────────────────────────────────────────────────
    elapsed_so_far = time.time() - t_total_start
    time_budget_g4 = max(8 * 3600 - elapsed_so_far, 3600)  # At least 1h for G4
    log(f"\nTime budget for Group 4: {time_budget_g4/3600:.1f}h")

    try:
        g4_results = run_group4(time_budget_s=time_budget_g4)
        log(f"\nGroup 4 complete. Elapsed: {(time.time()-t_total_start)/60:.1f} min")
    except Exception as e:
        log(f"GROUP 4 FAILED: {e}")
        traceback.print_exc()

    # ── Summary ──────────────────────────────────────────────────────────
    try:
        write_summary(g1_results, g2_results, g3_findings, g4_results)
    except Exception as e:
        log(f"SUMMARY FAILED: {e}")
        traceback.print_exc()

    total_time = time.time() - t_total_start
    log(f"\n{'='*60}")
    log(f"ALL DONE. Total wall time: {total_time/3600:.2f}h ({total_time/60:.0f} min)")
    log(f"{'='*60}")

    # Final git commit
    try:
        os.system('cd "$(dirname "$0")" && git add results/floor_analysis/ run_floor_analysis.py && '
                  'git commit -m "Floor analysis complete (all groups)" 2>/dev/null')
    except:
        pass


if __name__ == "__main__":
    main()
