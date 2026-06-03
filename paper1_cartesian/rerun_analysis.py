"""
Re-run Group 4 (scaling law analysis) and Group 5 (figures) with complete data.

Adds missing followup data points (FU-1B, FU-2A, FU-2B), enhances depth sweep
markers with NZ annotations, and writes updated SUMMARY.md with full scaling table.

Usage:
    python rerun_analysis.py
"""

import os
import sys
import csv
import json
import time
import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

from run_followup import (
    log, RESULTS_DIR, DTYPE_REAL,
    bucket_accuracy_4bit, bucket_accuracy_ternary,
    write_summary,
)
from config import DEVICE


def collect_all_scaling_data():
    """Gather every px/wt data point from all experiment directories."""
    data_points = []

    # ── Phase 4C (cubic 128³) ──────────────────────────────────────────
    cubic_map = {
        "4C-1": (16, 128, 128, 128),
        "4C-2": (32, 128, 128, 128),
        "4C-3": (64, 128, 128, 128),
        "4C-4": (128, 128, 128, 128),
    }
    for eid, (msize, vnx, vny, vnz) in cubic_map.items():
        hist_path = f"results/phase4/{eid}_history.json"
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
            log(f"  {eid}: {msize}×{msize} in {vnx}³, ppw={ppw}, MAE={worst:.6f}")

    # ── Floor Analysis (non-cubic aspect ratio sweep) ────────────────────
    floor_configs = [
        ("FL-4A", 32, 256, 256, 32),
        ("FL-4B", 32, 192, 192, 64),
        ("FL-4C", 32, 128, 128, 128),
        ("FL-4D", 32, 96, 96, 256),
    ]
    for eid, msize, vnx, vny, vnz in floor_configs:
        ckpt_path = f"results/floor_analysis/{eid}_checkpoint.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "cum_mae_history" in ckpt:
                worst = max(h[-1] for h in ckpt["cum_mae_history"])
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
            log(f"  {eid}: {msize}×{msize} in {vnx}x{vny}x{vnz}, ppw={ppw}, MAE={worst:.6f}")

    # Floor wide experiments
    for eid, msize in [("FL-4F", 128), ("FL-4G", 128), ("FL-4H", 256)]:
        ckpt_path = f"results/floor_analysis/{eid}_checkpoint.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "cum_mae_history" in ckpt:
                worst = max(h[-1] for h in ckpt["cum_mae_history"])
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
            log(f"  {eid}: {msize}×{msize} in 256x256x32, ppw={ppw}, MAE={worst:.6f}")

    # ── Wide Volume Group 3 (various matrix sizes in 256×256×32) ─────────
    wv_configs = [
        ("WV-3A", 16, 256, 256, 32),
        ("WV-3B", 32, 256, 256, 32),
        ("WV-3C", 64, 256, 256, 32),
        ("WV-3D", 128, 256, 256, 32),
        ("WV-3E", 256, 256, 256, 32),
    ]
    for eid, msize, vnx, vny, vnz in wv_configs:
        ckpt_path = f"results/wide_volume/checkpoints/{eid}_checkpoint.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "cum_mae_history" in ckpt:
                worst = max(h[-1] for h in ckpt["cum_mae_history"])
            else:
                continue
            ppw = (vnx // msize) * (vny // msize)
            data_points.append({
                "px_per_weight": ppw, "worst_mae": worst,
                "source": f"WideVol {eid}", "geometry": "wide",
                "volume": f"{vnx}x{vny}x{vnz}", "matrix_size": msize, "nz": vnz,
            })
            log(f"  {eid}: {msize}×{msize} in 256x256x32, ppw={ppw}, MAE={worst:.6f}")

    # ── Followup: FU-3A (512×512 in 1024×1024×32) ───────────────────────
    fu3_path = os.path.join(RESULTS_DIR, "checkpoints/FU-3A_checkpoint.pt")
    if os.path.exists(fu3_path):
        ckpt = torch.load(fu3_path, map_location="cpu", weights_only=False)
        worst = max(h[-1] for h in ckpt["cum_mae_history"])
        data_points.append({
            "px_per_weight": 4, "worst_mae": worst,
            "source": "FU-3A", "geometry": "extra-wide",
            "volume": "1024x1024x32", "matrix_size": 512, "nz": 32,
        })
        log(f"  FU-3A: 512×512 in 1024x1024x32, ppw=4, MAE={worst:.6f}")

    # ── Followup: FU-1B (128×128 N=4 in 256×256×32) ─────────────────────
    fu1b_path = os.path.join(RESULTS_DIR, "checkpoints/FU-1B_checkpoint.pt")
    if os.path.exists(fu1b_path):
        ckpt = torch.load(fu1b_path, map_location="cpu", weights_only=False)
        if "cum_mae_history" in ckpt:
            worst = max(h[-1] for h in ckpt["cum_mae_history"])
            data_points.append({
                "px_per_weight": 4, "worst_mae": worst,
                "source": "FU-1B", "geometry": "wide",
                "volume": "256x256x32", "matrix_size": 128, "nz": 32,
            })
            log(f"  FU-1B: 128×128 N=4 in 256x256x32, ppw=4, MAE={worst:.6f}")

    # ── Followup: FU-2A (256×256 N=4 in 256×256×32) ─────────────────────
    fu2a_path = os.path.join(RESULTS_DIR, "checkpoints/FU-2A_checkpoint.pt")
    if os.path.exists(fu2a_path):
        ckpt = torch.load(fu2a_path, map_location="cpu", weights_only=False)
        if "cum_mae_history" in ckpt:
            worst = max(h[-1] for h in ckpt["cum_mae_history"])
            data_points.append({
                "px_per_weight": 1, "worst_mae": worst,
                "source": "FU-2A", "geometry": "wide",
                "volume": "256x256x32", "matrix_size": 256, "nz": 32,
            })
            log(f"  FU-2A: 256×256 N=4 in 256x256x32, ppw=1, MAE={worst:.6f}")

    # ── Followup: FU-2B (256×256 N=2 in 256×256×32) ─────────────────────
    fu2b_path = os.path.join(RESULTS_DIR, "checkpoints/FU-2B_checkpoint.pt")
    if os.path.exists(fu2b_path):
        ckpt = torch.load(fu2b_path, map_location="cpu", weights_only=False)
        if "cum_mae_history" in ckpt:
            worst = max(h[-1] for h in ckpt["cum_mae_history"])
            data_points.append({
                "px_per_weight": 1, "worst_mae": worst,
                "source": "FU-2B", "geometry": "wide",
                "volume": "256x256x32", "matrix_size": 256, "nz": 32,
            })
            log(f"  FU-2B: 256×256 N=2 in 256x256x32, ppw=1, MAE={worst:.6f}")

    # ── Followup: FU-8A (256×256 in 512×512×32) ─────────────────────────
    fu8_path = os.path.join(RESULTS_DIR, "checkpoints/FU-8A_checkpoint.pt")
    if os.path.exists(fu8_path):
        ckpt = torch.load(fu8_path, map_location="cpu", weights_only=False)
        worst = max(h[-1] for h in ckpt["cum_mae_history"])
        data_points.append({
            "px_per_weight": 4, "worst_mae": worst,
            "source": "FU-8A", "geometry": "wide-512",
            "volume": "512x512x32", "matrix_size": 256, "nz": 32,
        })
        log(f"  FU-8A: 256×256 in 512x512x32, ppw=4, MAE={worst:.6f}")

    # ── Depth sweep: FU-7A/7B/7D + WV-2A baseline ───────────────────────
    for eid, nz_val in [("FU-7A", 8), ("FU-7B", 16), ("FU-7D", 64)]:
        ckpt_path = os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            worst = max(h[-1] for h in ckpt["cum_mae_history"])
            data_points.append({
                "px_per_weight": 64, "worst_mae": worst,
                "source": f"Depth {eid}", "geometry": f"depth-{nz_val}",
                "volume": f"256x256x{nz_val}", "matrix_size": 32, "nz": nz_val,
            })
            log(f"  {eid}: 32×32 in 256x256x{nz_val}, ppw=64, MAE={worst:.6f}")

    wv2a_path = "results/wide_volume/checkpoints/WV-2A_checkpoint.pt"
    if os.path.exists(wv2a_path):
        ckpt = torch.load(wv2a_path, map_location="cpu", weights_only=False)
        worst = max(h[-1] for h in ckpt["cum_mae_history"])
        data_points.append({
            "px_per_weight": 64, "worst_mae": worst,
            "source": "WV-2A (NZ=32 baseline)", "geometry": "depth-32",
            "volume": "256x256x32", "matrix_size": 32, "nz": 32,
        })
        log(f"  WV-2A: NZ=32 baseline, ppw=64, MAE={worst:.6f}")

    # Write CSV
    csv_path = os.path.join(RESULTS_DIR, "scaling_law_data.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "px_per_weight", "worst_mae", "source", "geometry",
            "volume", "matrix_size", "nz"])
        writer.writeheader()
        writer.writerows(data_points)
    log(f"\nScaling law: {len(data_points)} data points → {csv_path}")

    return data_points


def generate_all_figures(scaling_data):
    """Generate all Paper 1 figures with enhanced depth sweep visualization."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    FIG_DIR = os.path.join(RESULTS_DIR, "figures")
    os.makedirs(FIG_DIR, exist_ok=True)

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

    # ── Fig 1: Pixels-per-weight scaling law (ENHANCED) ────────────────
    if scaling_data:
        log("  Generating fig_pixels_per_weight (enhanced)...")
        fig, ax = plt.subplots(1, 1, figsize=(9, 6.5))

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

        # Separate depth sweep points for special handling
        depth_points = []
        main_points = []
        for dp in scaling_data:
            if dp["geometry"].startswith("depth-"):
                depth_points.append(dp)
            else:
                main_points.append(dp)

        # Plot main points
        for dp in main_points:
            geo = dp["geometry"]
            color = geo_colors.get(geo, "#7f7f7f")
            marker = geo_markers.get(geo, "o")
            ax.scatter(dp["px_per_weight"], dp["worst_mae"],
                       c=color, marker=marker, s=80, zorder=5, alpha=0.8)

        # Plot depth sweep with NZ annotations and distinct per-NZ markers
        depth_markers = {8: "v", 16: "<", 32: "X", 64: ">"}
        depth_color = "#8c564b"
        for dp in depth_points:
            nz = dp["nz"]
            marker = depth_markers.get(nz, "X")
            ax.scatter(dp["px_per_weight"], dp["worst_mae"],
                       c=depth_color, marker=marker, s=100, zorder=6, alpha=0.9,
                       edgecolors="black", linewidths=0.5)
            # Annotate NZ value
            ax.annotate(f"NZ={nz}",
                        (dp["px_per_weight"], dp["worst_mae"]),
                        textcoords="offset points",
                        xytext=(8, 4 if nz in (8, 64) else -12),
                        fontsize=7, color=depth_color, fontweight="bold")

        # Fit trend line (exclude depth sweep — they share ppw=64, confound the fit)
        ppw_arr = np.array([dp["px_per_weight"] for dp in main_points], dtype=float)
        mae_arr = np.array([dp["worst_mae"] for dp in main_points], dtype=float)
        mask = (ppw_arr > 0) & (mae_arr > 0)
        if mask.sum() >= 2:
            log_ppw = np.log10(ppw_arr[mask])
            log_mae = np.log10(mae_arr[mask])
            coeffs = np.polyfit(log_ppw, log_mae, 1)
            fit_x = np.logspace(np.log10(ppw_arr[mask].min() * 0.5),
                                np.log10(ppw_arr[mask].max() * 2), 100)
            fit_y = 10 ** np.polyval(coeffs, np.log10(fit_x))
            ax.plot(fit_x, fit_y, "k--", alpha=0.4, linewidth=1,
                    label=f"Fit: MAE ~ ppw^{{{coeffs[0]:.2f}}}")
            log(f"    Scaling exponent: {coeffs[0]:.3f}")

        # Legend
        handles = []
        for geo, color in geo_colors.items():
            marker = geo_markers.get(geo, "o")
            handles.append(Line2D([0], [0], marker=marker, color="w",
                                   markerfacecolor=color, markersize=8, label=geo))
        # Depth sweep sub-legend
        for nz, marker in sorted(depth_markers.items()):
            handles.append(Line2D([0], [0], marker=marker, color="w",
                                   markerfacecolor=depth_color, markersize=8,
                                   markeredgecolor="black", markeredgewidth=0.5,
                                   label=f"depth NZ={nz}"))
        handles.append(Line2D([0], [0], linestyle="--", color="k", alpha=0.4,
                               label="Trend fit"))

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Pixels per Weight (spatial sampling)")
        ax.set_ylabel("Worst MAE across N matrices")
        ax.set_title("Precision vs Spatial Sampling — All Experiments\n"
                      "Depth sweep (NZ) shown as secondary axis at ppw=64")
        ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=2)
        ax.grid(True, which="both", alpha=0.2)

        for fmt in ["png", "pdf"]:
            fig.savefig(os.path.join(FIG_DIR, f"fig_pixels_per_weight.{fmt}"),
                        dpi=300, bbox_inches="tight")
        plt.close(fig)
        log("    Saved fig_pixels_per_weight")

    # ── Fig 2: 4-bit accuracy comparison ───────────────────────────────
    log("  Generating fig_4bit_accuracy_comparison...")
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    wide_data = {}
    for eid, msize in [("WV-3A", 16), ("WV-3B", 32), ("WV-3C", 64),
                        ("WV-3D", 128), ("WV-3E", 256)]:
        ckpt_path = f"results/wide_volume/checkpoints/{eid}_checkpoint.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            W_r = ckpt.get("W_readouts", [])
            W_i = ckpt.get("W_intendeds", [])
            if W_r and W_i:
                accs = [bucket_accuracy_4bit(W_r[j], W_i[j]) for j in range(len(W_r))]
                wide_data[msize] = min(accs) * 100
                log(f"    {eid} 4-bit: {min(accs)*100:.1f}%")

    cubic_data = {}
    for eid, msize in [("4C-Q4-1", 16), ("4C-Q4-2", 32),
                        ("4C-Q4-3", 64), ("4C-Q4-4", 128)]:
        ckpt_path = f"results/quantisation/{eid}_checkpoint.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            W_r = ckpt.get("W_readouts", [])
            W_i = ckpt.get("W_intendeds", [])
            if W_r and W_i:
                accs = [bucket_accuracy_4bit(W_r[j], W_i[j]) for j in range(len(W_r))]
                cubic_data[msize] = min(accs) * 100
                log(f"    {eid} 4-bit: {min(accs)*100:.1f}%")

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

    # Followup data
    for eid, msize, label, marker, color in [
        ("FU-3A", 512, "1024² vol", "D", "#d62728"),
        ("FU-8A", 256, "512² vol", "P", "#9467bd"),
    ]:
        ckpt_path = os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            W_r = ckpt.get("W_readouts", [])
            W_i = ckpt.get("W_intendeds", [])
            if W_r and W_i:
                accs = [bucket_accuracy_4bit(W_r[j], W_i[j]) for j in range(len(W_r))]
                ax.scatter(msize, min(accs) * 100, marker=marker, color=color,
                          s=120, zorder=5, label=f"{label} ({min(accs)*100:.1f}%)")
                log(f"    {eid} 4-bit: {min(accs)*100:.1f}%")

    ax.axhline(95, color="gray", linestyle=":", alpha=0.5, label="95% target")
    ax.set_xlabel("Matrix Size (rows = cols)")
    ax.set_ylabel("Worst-case 4-bit Bucket Accuracy (%)")
    ax.set_title("4-bit Accuracy: Cubic vs Wide Volumes")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale("log", base=2)

    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig_4bit_accuracy_comparison.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    log("    Saved fig_4bit_accuracy_comparison")

    # ── Fig 3: N scaling ───────────────────────────────────────────────
    log("  Generating fig_n_scaling...")
    fig, ax1 = plt.subplots(1, 1, figsize=(8, 5))
    ax2 = ax1.twinx()

    n_data = {}
    for eid, n_val in [("WV-4A", 2), ("WV-4B", 4), ("WV-4C", 8),
                        ("WV-4D", 10), ("WV-4E", 12)]:
        ckpt_path = f"results/wide_volume/checkpoints/{eid}_checkpoint.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "cum_mae_history" in ckpt:
                worst = max(h[-1] for h in ckpt["cum_mae_history"])
                W_r = ckpt.get("W_readouts", [])
                W_i = ckpt.get("W_intendeds", [])
                acc4 = None
                if W_r and W_i:
                    accs = [bucket_accuracy_4bit(W_r[j], W_i[j]) for j in range(len(W_r))]
                    acc4 = min(accs) * 100
                n_data[n_val] = {"mae": worst, "acc4": acc4}

    if n_data:
        ns = sorted(n_data.keys())
        maes = [n_data[n]["mae"] for n in ns]
        accs = [n_data[n]["acc4"] for n in ns]

        ax1.plot(ns, maes, "o-", color="#1f77b4", markersize=10, linewidth=2)
        ax1.set_xlabel("Number of Stored Matrices (N)")
        ax1.set_ylabel("Worst MAE", color="#1f77b4")
        ax1.tick_params(axis="y", labelcolor="#1f77b4")

        if all(a is not None for a in accs):
            ax2.plot(ns, accs, "s--", color="#d62728", markersize=10, linewidth=2)
            ax2.set_ylabel("Worst 4-bit Accuracy (%)", color="#d62728")
            ax2.tick_params(axis="y", labelcolor="#d62728")
            ax2.axhline(95, color="gray", linestyle=":", alpha=0.3)

        ax1.axvline(4, color="gray", linestyle=":", alpha=0.4, label="N=4 sweet spot")
        ax1.set_title("N Scaling: 32×32 in 256×256×32")
        ax1.legend(loc="upper left")
        ax1.grid(True, alpha=0.3)

    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig_n_scaling.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    log("    Saved fig_n_scaling")

    # ── Fig 4: Aspect ratio ────────────────────────────────────────────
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
                ar_data.append({"ar": vnx / vnz, "worst_mae": worst,
                              "label": f"{vnx}×{vny}×{vnz}"})

    if ar_data:
        ar_data.sort(key=lambda d: d["ar"])
        ars = [d["ar"] for d in ar_data]
        maes = [d["worst_mae"] for d in ar_data]

        ax.plot(ars, maes, "o-", color="#1f77b4", markersize=10, linewidth=2)
        for d in ar_data:
            ax.annotate(d["label"], (d["ar"], d["worst_mae"]),
                        textcoords="offset points", xytext=(0, 10),
                        ha="center", fontsize=8)

        ax.set_xlabel("Aspect Ratio (NX / NZ)")
        ax.set_ylabel("Worst MAE")
        ax.set_title("Aspect Ratio Sensitivity\n(32×32, N=2, ~2M voxels)")
        ax.grid(True, alpha=0.3)
        ax.set_xscale("log", base=2)

    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"fig_aspect_ratio.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    log("    Saved fig_aspect_ratio")

    # ── Fig 5: Stress test ─────────────────────────────────────────────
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

    # ── Fig 8: 200-round stability ─────────────────────────────────────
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

    # ── Fig 9: Depth sweep ─────────────────────────────────────────────
    log("  Generating fig_depth_sweep...")
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    depth_data = []
    for eid, nz_val in [("FU-7A", 8), ("FU-7B", 16), ("FU-7D", 64)]:
        ckpt_path = os.path.join(RESULTS_DIR, f"checkpoints/{eid}_checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            worst = max(h[-1] for h in ckpt["cum_mae_history"])
            depth_data.append({"nz": nz_val, "worst_mae": worst})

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
        for d in depth_data:
            ax.annotate(f"NZ={d['nz']}\nMAE={d['worst_mae']:.4f}",
                        (d["nz"], d["worst_mae"]),
                        textcoords="offset points", xytext=(0, 12),
                        ha="center", fontsize=8)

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

    log("  All figures regenerated.")


def write_enhanced_summary(all_results, scaling_data):
    """Write SUMMARY.md with full scaling law data table."""

    lines = []
    lines.append("# Paper 1 Follow-Up — Summary\n")
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M')}\n")
    lines.append(f"Device: {DEVICE}\n")

    # Group 1
    g1 = all_results.get("group1", [])
    if g1:
        lines.append("\n## Group 1: Push 128×128 N=4 Past 95%\n")
        lines.append("| exp_id | max_iter | worst MAE | 4-bit acc | ternary acc | wall time |")
        lines.append("|--------|----------|-----------|-----------|-------------|-----------|")
        for r in g1:
            acc4 = f"{float(r['final_4bit_acc'])*100:.1f}%" if r.get('final_4bit_acc') not in (None, "", "—") else "—"
            acct = f"{float(r['final_ternary_acc'])*100:.1f}%" if r.get('final_ternary_acc') not in (None, "", "—") else "—"
            lines.append(f"| {r['exp_id']} | {r['max_iter']} | {float(r['worst_mae']):.6f} | {acc4} | {acct} | {float(r['wall_time_s']):.0f}s |")

    # Group 2
    g2 = all_results.get("group2", [])
    if g2:
        lines.append("\n## Group 2: 256×256 with N=4 at Pixel Limit\n")
        lines.append("| exp_id | N | worst MAE | 4-bit acc | ternary acc | wall time |")
        lines.append("|--------|---|-----------|-----------|-------------|-----------|")
        for r in g2:
            acc4 = f"{float(r['final_4bit_acc'])*100:.1f}%" if r.get('final_4bit_acc') not in (None, "", "—") else "—"
            acct = f"{float(r['final_ternary_acc'])*100:.1f}%" if r.get('final_ternary_acc') not in (None, "", "—") else "—"
            lines.append(f"| {r['exp_id']} | {r['N']} | {float(r['worst_mae']):.6f} | {acc4} | {acct} | {float(r['wall_time_s']):.0f}s |")

    # Group 3
    g3 = all_results.get("group3", [])
    if g3:
        lines.append("\n## Group 3: 512×512 Scaling Anchor\n")
        lines.append("| exp_id | volume | worst MAE | 4-bit acc | ternary acc | rounds | wall time |")
        lines.append("|--------|--------|-----------|-----------|-------------|--------|-----------|")
        for r in g3:
            acc4 = f"{float(r['final_4bit_acc'])*100:.1f}%" if r.get('final_4bit_acc') not in (None, "", "—") else "—"
            acct = f"{float(r['final_ternary_acc'])*100:.1f}%" if r.get('final_ternary_acc') not in (None, "", "—") else "—"
            vol = r.get('volume', '?')
            rounds = r.get('num_rounds_completed', '?')
            lines.append(f"| {r['exp_id']} | {vol} | {float(r['worst_mae']):.6f} | {acc4} | {acct} | {rounds} | {float(r['wall_time_s']):.0f}s |")

    # Group 6
    g6 = all_results.get("group6", [])
    if g6:
        lines.append("\n## Group 6: 200-Round Stability\n")
        lines.append("| exp_id | matrix | target | worst MAE | 4-bit acc | ternary acc | wall time |")
        lines.append("|--------|--------|--------|-----------|-----------|-------------|-----------|")
        for r in g6:
            acc4 = f"{float(r['final_4bit_acc'])*100:.1f}%" if r.get('final_4bit_acc') not in (None, "", "—") else "—"
            acct = f"{float(r['final_ternary_acc'])*100:.1f}%" if r.get('final_ternary_acc') not in (None, "", "—") else "—"
            lines.append(f"| {r['exp_id']} | {r['matrix_size']}×{r['matrix_size']} | "
                         f"{r['target_type']} | {float(r['worst_mae']):.6f} | {acc4} | {acct} | "
                         f"{float(r['wall_time_s']):.0f}s |")

    # Group 7
    g7 = all_results.get("group7", [])
    if g7:
        lines.append("\n## Group 7: Depth Sweep\n")
        lines.append("| exp_id | volume | NZ | worst MAE | mean MAE | wall time |")
        lines.append("|--------|--------|----|-----------|----------|-----------|")
        for r in g7:
            lines.append(f"| {r['exp_id']} | {r['volume']} | {r['nz']} | "
                         f"{float(r['worst_mae']):.6f} | {float(r['mean_mae']):.6f} | {float(r['wall_time_s']):.0f}s |")

    # Group 8
    g8 = all_results.get("group8", [])
    if g8:
        lines.append("\n## Group 8: Intermediate Scaling (512×512×32)\n")
        lines.append("| exp_id | volume | worst MAE | 4-bit acc | ternary acc | wall time |")
        lines.append("|--------|--------|-----------|-----------|-------------|-----------|")
        for r in g8:
            acc4 = f"{float(r['final_4bit_acc'])*100:.1f}%" if r.get('final_4bit_acc') not in (None, "", "—") else "—"
            acct = f"{float(r['final_ternary_acc'])*100:.1f}%" if r.get('final_ternary_acc') not in (None, "", "—") else "—"
            lines.append(f"| {r['exp_id']} | {r['volume']} | {float(r['worst_mae']):.6f} | {acc4} | {acct} | {float(r['wall_time_s']):.0f}s |")

    # ── Full Scaling Law Table ──────────────────────────────────────────
    if scaling_data:
        lines.append(f"\n## Group 4: Pixels-per-Weight Scaling Law — {len(scaling_data)} data points\n")
        lines.append("| ppw | worst MAE | source | geometry | volume | matrix | NZ |")
        lines.append("|-----|-----------|--------|----------|--------|--------|----|")
        # Sort by ppw descending, then by MAE
        sorted_data = sorted(scaling_data, key=lambda d: (-d["px_per_weight"], d["worst_mae"]))
        for d in sorted_data:
            lines.append(f"| {d['px_per_weight']} | {d['worst_mae']:.6f} | {d['source']} | "
                         f"{d['geometry']} | {d['volume']} | {d['matrix_size']}×{d['matrix_size']} | {d['nz']} |")

        # Compute and report fit
        main_pts = [d for d in scaling_data if not d["geometry"].startswith("depth-")]
        if len(main_pts) >= 2:
            ppw_arr = np.array([d["px_per_weight"] for d in main_pts], dtype=float)
            mae_arr = np.array([d["worst_mae"] for d in main_pts], dtype=float)
            mask = (ppw_arr > 0) & (mae_arr > 0)
            if mask.sum() >= 2:
                coeffs = np.polyfit(np.log10(ppw_arr[mask]), np.log10(mae_arr[mask]), 1)
                lines.append(f"\n**Scaling fit (excluding depth sweep):** MAE ~ ppw^{coeffs[0]:.3f}")
                lines.append(f"  - Exponent: {coeffs[0]:.3f}")
                lines.append(f"  - Intercept (log10): {coeffs[1]:.3f}")

        lines.append(f"\nSee `scaling_law_data.csv` and `figures/fig_pixels_per_weight.png`")

    lines.append("\n\n## Figures\n")
    lines.append("All figures in `results/followup/figures/` (PNG 300dpi + PDF vector)\n")

    summary_path = os.path.join(RESULTS_DIR, "SUMMARY.md")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines))
    log(f"SUMMARY written to {summary_path}")


def load_all_csv_results():
    """Load all group results from CSVs."""
    all_results = {}

    csv_specs = {
        "group1": ("group1_128x128_push.csv",
                   ["worst_mae", "final_4bit_acc", "final_ternary_acc", "avg_round_time_s", "wall_time_s", "vram_mb"],
                   ["matrix_size", "N", "max_iter"]),
        "group2": ("group2_256x256_n4.csv",
                   ["worst_mae", "final_4bit_acc", "final_ternary_acc", "avg_round_time_s", "wall_time_s", "vram_mb"],
                   ["matrix_size", "N", "max_iter"]),
        "group3": ("group3_512x512.csv",
                   ["worst_mae", "final_4bit_acc", "final_ternary_acc", "avg_round_time_s", "wall_time_s", "vram_mb"],
                   ["matrix_size", "N", "max_iter", "pixels_per_weight", "num_rounds_completed"]),
        "group6": ("group6_stability.csv",
                   ["worst_mae", "final_4bit_acc", "final_ternary_acc", "avg_round_time_s", "wall_time_s", "vram_mb"],
                   ["matrix_size", "N", "max_iter", "num_rounds"]),
        "group7": ("group7_depth_sweep.csv",
                   ["worst_mae", "mean_mae", "avg_round_time_s", "wall_time_s"],
                   ["matrix_size", "N", "nz"]),
        "group8": ("group8_intermediate.csv",
                   ["worst_mae", "final_4bit_acc", "final_ternary_acc", "avg_round_time_s", "wall_time_s"],
                   ["matrix_size", "N", "pixels_per_weight"]),
    }

    for group_key, (filename, float_keys, int_keys) in csv_specs.items():
        csv_path = os.path.join(RESULTS_DIR, filename)
        if os.path.exists(csv_path):
            with open(csv_path) as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                for k in float_keys:
                    if k in r and r[k] != "":
                        r[k] = float(r[k])
                for k in int_keys:
                    if k in r and r[k] != "":
                        r[k] = int(r[k])
            all_results[group_key] = rows

    return all_results


def main():
    log("\n" + "=" * 60)
    log("RE-ANALYSIS: Complete Scaling Law + All Figures")
    log(f"Device: {DEVICE}")
    log("=" * 60)

    # Step 1: Collect all scaling data
    log("\n--- Collecting scaling law data from all directories ---")
    scaling_data = collect_all_scaling_data()

    # Step 2: Generate all figures
    log("\n--- Generating all figures ---")
    generate_all_figures(scaling_data)

    # Step 3: Load all CSV results and write enhanced summary
    log("\n--- Writing enhanced SUMMARY.md ---")
    all_results = load_all_csv_results()
    write_enhanced_summary(all_results, scaling_data)

    log("\nDone.")


if __name__ == "__main__":
    main()
