"""Generate publication-quality figures for Paper 1."""

import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import os
from pathlib import Path
from scipy.optimize import curve_fit

# ── Style setup ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'legend.fontsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'mathtext.fontset': 'cm',
})

ROOT = Path(os.environ.get("PAPER1_ROOT", Path(__file__).resolve().parent.parent))
OUT = ROOT / "results" / "paper1_figures"
OUT.mkdir(parents=True, exist_ok=True)

H100_CKPT = ROOT / "results" / "phase4_h100" / "phase4" / "checkpoints"
H100_PHASE4 = ROOT / "results" / "phase4_h100" / "phase4"
LOCAL_PHASE4 = ROOT / "results" / "phase4"

notes = []  # Collect notes for SUMMARY.md


def save_fig(fig, name):
    """Save figure as both PNG and PDF."""
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"  Saved {name}.png and {name}.pdf")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Voxel Cross-Sections
# ═══════════════════════════════════════════════════════════════════════════════
print("Figure 2: Voxel Cross-Sections")
try:
    ckpt_early = torch.load(H100_CKPT / "4E-1_round50.pt", map_location='cpu', weights_only=False)
    ckpt_late = torch.load(H100_CKPT / "4E-1_round200.pt", map_location='cpu', weights_only=False)

    vol_early = ckpt_early['volume'].numpy()
    vol_late = ckpt_late['volume'].numpy()

    # Subtract mean to get Δn (perturbation from base refractive index)
    n_base = vol_early.mean()
    vol_early = vol_early - n_base
    vol_late = vol_late - n_base

    # Central xy-slice (z = NZ//2)
    z_mid = vol_early.shape[2] // 2
    slice_early = vol_early[:, :, z_mid]
    slice_late = vol_late[:, :, z_mid]
    diff = slice_late - slice_early

    # Use 99th percentile for colorbar limits to reveal structure
    vmax_div = np.percentile(np.abs(np.concatenate([slice_early.ravel(), slice_late.ravel()])), 99)
    vmax_diff = np.percentile(np.abs(diff).ravel(), 99)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))

    im0 = axes[0].imshow(slice_early.T, origin='lower', cmap='RdBu_r',
                          vmin=-vmax_div, vmax=vmax_div, aspect='equal')
    axes[0].set_xlabel('$x$')
    axes[0].set_ylabel('$y$')
    axes[0].text(0.05, 0.92, '(a)', transform=axes[0].transAxes,
                 fontsize=10, fontweight='bold', va='top',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8))

    im1 = axes[1].imshow(slice_late.T, origin='lower', cmap='RdBu_r',
                          vmin=-vmax_div, vmax=vmax_div, aspect='equal')
    axes[1].set_xlabel('$x$')
    axes[1].set_yticklabels([])
    axes[1].text(0.05, 0.92, '(b)', transform=axes[1].transAxes,
                 fontsize=10, fontweight='bold', va='top',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8))

    im2 = axes[2].imshow(np.abs(diff).T, origin='lower', cmap='viridis',
                          vmin=0, vmax=vmax_diff, aspect='equal')
    axes[2].set_xlabel('$x$')
    axes[2].set_yticklabels([])
    axes[2].text(0.05, 0.92, '(c)', transform=axes[2].transAxes,
                 fontsize=10, fontweight='bold', va='top',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8))

    # Shared colorbar for (a) and (b)
    cbar_ax1 = fig.add_axes([0.12, -0.03, 0.42, 0.025])
    cb1 = fig.colorbar(im0, cax=cbar_ax1, orientation='horizontal')
    cb1.set_label(r'$\Delta n$')

    # Colorbar for (c)
    cbar_ax2 = fig.add_axes([0.62, -0.03, 0.25, 0.025])
    cb2 = fig.colorbar(im2, cax=cbar_ax2, orientation='horizontal')
    cb2.set_label(r'$|\Delta n_{200} - \Delta n_{50}|$')

    fig.subplots_adjust(wspace=0.08)
    save_fig(fig, "fig2_voxel_slices")
    notes.append(("fig2_voxel_slices", "4E-1 checkpoints: round 50 (earliest) and round 200. "
                   "Central xy-slice at z=64. Note: round 0 checkpoint not available; "
                   "used round 50 as earliest."))
except Exception as e:
    print(f"  FAILED: {e}")
    notes.append(("fig2_voxel_slices", f"SKIPPED — {e}"))


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Ablation Comparison (bar chart — only final values available)
# ═══════════════════════════════════════════════════════════════════════════════
print("Figure 3: Ablation Comparison")
try:
    conditions = ['Full BPM\n(baseline)', 'Random\nprojection', 'Phase-only\nBPM']
    values = [0.049037, 0.196242, 0.510300]
    colors = ['#2166ac', '#b2182b', '#808080']

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    bars = ax.bar(conditions, values, color=colors, width=0.55, edgecolor='black', linewidth=0.5)

    # Value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_ylabel('Worst cumulative MAE')
    ax.set_ylim(0, 0.6)
    ax.axhline(y=0.1, color='grey', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.text(2.35, 0.105, 'quality gate', fontsize=7, color='grey', va='bottom')

    save_fig(fig, "fig3_ablation")
    notes.append(("fig3_ablation", "Phase 3 data: BPM baseline (exp 0, w2_cum_mae=0.049), "
                   "random projection (exp 13, 0.196), phase-only BPM (exp 4, 0.510). "
                   "Bar chart since only final values available per condition."))
except Exception as e:
    print(f"  FAILED: {e}")
    notes.append(("fig3_ablation", f"SKIPPED — {e}"))


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Overparameterisation Scaling Law
# ═══════════════════════════════════════════════════════════════════════════════
print("Figure 4: Overparameterisation Scaling Law")
try:
    # 128³ data points (blue)
    R_128 = np.array([4096, 1024, 256, 64])
    mae_128 = np.array([0.039, 0.074, 0.096, 0.117])
    labels_128 = ['16×16', '32×32', '64×64', '128×128']

    # 256³ data point (red)
    R_256 = np.array([512])
    mae_256 = np.array([0.161])

    # Fit log-linear: mae = a * log(R) + b  through 128³ points
    def log_linear(x, a, b):
        return a * np.log10(x) + b

    popt, _ = curve_fit(log_linear, R_128, mae_128)
    a, b = popt

    R_fit = np.logspace(np.log10(50), np.log10(5000), 200)
    mae_fit = log_linear(R_fit, a, b)

    fig, ax = plt.subplots(figsize=(4.0, 3.2))

    # Trendline
    ax.plot(R_fit, mae_fit, '-', color='#2166ac', linewidth=1.0, alpha=0.5,
            label=f'Fit: MAE = {a:.3f} log$_{{10}}R$ + {b:.3f}')

    # 128³ points
    ax.scatter(R_128, mae_128, c='#2166ac', s=50, zorder=5, marker='o',
               edgecolors='black', linewidth=0.5, label=r'128$^3$ volume')

    # Label matrix sizes
    for r, m, lbl in zip(R_128, mae_128, labels_128):
        ax.annotate(lbl, (r, m), textcoords='offset points',
                    xytext=(8, 5), fontsize=7, color='#2166ac')

    # 256³ point (red)
    ax.scatter(R_256, mae_256, c='#b2182b', s=70, zorder=5, marker='D',
               edgecolors='black', linewidth=0.5, label=r'256$^3$ volume (128×128)')

    # Quality gate
    ax.axhline(y=0.1, color='grey', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.text(55, 0.103, 'quality gate', fontsize=7, color='grey', va='bottom')

    ax.set_xscale('log')
    ax.set_xlabel('Overparameterisation ratio $R$')
    ax.set_ylabel('Worst cumulative MAE')
    ax.set_xlim(40, 6000)
    ax.set_ylim(0, 0.20)
    ax.legend(loc='upper right', fontsize=7, framealpha=0.9)

    save_fig(fig, "fig4_overparam_scaling")
    notes.append(("fig4_overparam_scaling", "4C results: 16×16/32×32/64×64/128×128 at 128³ "
                   f"(blue), 128×128 at 256³ (red). Log-linear fit: MAE = {a:.3f} log10(R) + {b:.3f}. "
                   "Red point sits above trendline despite higher R — solver bottleneck evidence."))
except Exception as e:
    print(f"  FAILED: {e}")
    notes.append(("fig4_overparam_scaling", f"SKIPPED — {e}"))


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5: Stress Test Trajectory (4E)
# ═══════════════════════════════════════════════════════════════════════════════
print("Figure 5: Stress Test Trajectory")
try:
    with open(H100_PHASE4 / "4E-1_history.json") as f:
        hist = json.load(f)

    cum_mae = hist['cum_mae_history']  # 4 matrices × 200 rounds
    n_matrices = len(cum_mae)
    n_rounds = len(cum_mae[0])

    # Angles: 4 matrices at 5° spacing, centered
    # From research log: M0=-7.5°, M1=-2.5°, M2=+2.5°, M3=+7.5°
    angles = [-7.5, -2.5, 2.5, 7.5]
    colors = ['#08519c', '#3182bd', '#6baed6', '#41ab5d']
    rounds = np.arange(1, n_rounds + 1)

    fig, ax = plt.subplots(figsize=(5.5, 3.2))

    for i in range(n_matrices):
        ax.plot(rounds, cum_mae[i], color=colors[i], linewidth=0.8,
                label=f'M{i} ({angles[i]:+.1f}°)')

    # Quality gate
    ax.axhline(y=0.1, color='grey', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.text(195, 0.102, 'quality gate', fontsize=7, color='grey',
            ha='right', va='bottom')

    ax.set_xlabel('Round')
    ax.set_ylabel('Cumulative MAE')
    ax.set_xlim(1, 200)
    ax.set_ylim(0, 0.12)
    ax.legend(loc='upper right', fontsize=7, framealpha=0.9, ncol=2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    save_fig(fig, "fig5_stress_trajectory")
    notes.append(("fig5_stress_trajectory", f"4E-1 history: {n_matrices} matrices, {n_rounds} rounds. "
                   "Shows initial correction (rounds 1–20), stationary regime (30+), "
                   "transient spike ~round 90, and self-correction."))
except Exception as e:
    print(f"  FAILED: {e}")
    notes.append(("fig5_stress_trajectory", f"SKIPPED — {e}"))


# ═══════════════════════════════════════════════════════════════════════════════
# Write SUMMARY.md
# ═══════════════════════════════════════════════════════════════════════════════
summary_lines = ["# Paper 1 Figures — Summary\n"]
for name, note in notes:
    summary_lines.append(f"## {name}")
    summary_lines.append(f"- **Files:** `{name}.png`, `{name}.pdf`")
    summary_lines.append(f"- **Notes:** {note}\n")

(OUT / "SUMMARY.md").write_text("\n".join(summary_lines))
print("\nDone. All figures saved to results/paper1_figures/")
