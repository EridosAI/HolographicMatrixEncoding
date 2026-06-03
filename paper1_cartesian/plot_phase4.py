"""
Phase 4: Plotting utilities.
Generates all required figures from experiment history JSON files.
"""

import json
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = "results/phase4"


def load_history(exp_id):
    path = os.path.join(RESULTS_DIR, f"{exp_id}_history.json")
    with open(path) as f:
        return json.load(f)


def plot_4b_channels(exp_ids, labels):
    """worst_mae vs N matrices"""
    fig, ax = plt.subplots(figsize=(8, 5))
    ns = []
    worst_maes = []
    for eid, label in zip(exp_ids, labels):
        h = load_history(eid)
        n = h["args"]["n_matrices"]
        ns.append(n)
        worst_maes.append(max(h["final_maes"]))
    ax.plot(ns, worst_maes, 'o-', markersize=8, linewidth=2)
    for n, m in zip(ns, worst_maes):
        ax.annotate(f'{m:.4f}', (n, m), textcoords="offset points",
                    xytext=(0, 10), ha='center', fontsize=9)
    ax.set_xlabel("Number of matrices (N)")
    ax.set_ylabel("Worst cumulative MAE")
    ax.set_title("Phase 4B: Channel Scaling")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "phase4b_channels.png"), dpi=150)
    print(f"Saved phase4b_channels.png")
    plt.close()


def plot_4c_matrix_size(exp_ids, labels):
    """worst_mae vs matrix size"""
    fig, ax = plt.subplots(figsize=(8, 5))
    sizes = []
    worst_maes = []
    for eid, label in zip(exp_ids, labels):
        h = load_history(eid)
        s = h["args"]["matrix_rows"]
        sizes.append(s)
        worst_maes.append(max(h["final_maes"]))
    ax.plot(sizes, worst_maes, 's-', markersize=8, linewidth=2, color='tab:orange')
    for s, m in zip(sizes, worst_maes):
        ax.annotate(f'{m:.4f}', (s, m), textcoords="offset points",
                    xytext=(0, 10), ha='center', fontsize=9)
    ax.set_xlabel("Matrix size (NxN)")
    ax.set_ylabel("Worst cumulative MAE")
    ax.set_title("Phase 4C: Matrix Size Scaling")
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "phase4c_matrix_size.png"), dpi=150)
    print(f"Saved phase4c_matrix_size.png")
    plt.close()


def plot_4c_overparam(exp_ids, labels):
    """worst_mae vs overparameterisation ratio (KEY FIGURE)"""
    fig, ax = plt.subplots(figsize=(8, 5))
    ratios = []
    worst_maes = []
    annotations = []
    for eid, label in zip(exp_ids, labels):
        h = load_history(eid)
        args = h["args"]
        vol_size = args["volume_nx"] * args["volume_ny"] * args["volume_nz"]
        mat_params = args["n_matrices"] * args["matrix_rows"] * args["matrix_cols"]
        ratio = vol_size / mat_params
        ratios.append(ratio)
        worst_maes.append(max(h["final_maes"]))
        annotations.append(label)

    ax.plot(ratios, worst_maes, 'D-', markersize=8, linewidth=2, color='tab:green')
    for r, m, a in zip(ratios, worst_maes, annotations):
        ax.annotate(f'{a}\n{m:.4f}', (r, m), textcoords="offset points",
                    xytext=(0, 12), ha='center', fontsize=8)

    ax.set_xlabel("Overparameterisation ratio (volume voxels / matrix params)")
    ax.set_ylabel("Worst cumulative MAE")
    ax.set_title("Phase 4C: Overparameterisation Ratio vs Precision")
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "phase4c_overparam.png"), dpi=150)
    print(f"Saved phase4c_overparam.png")
    plt.close()


def plot_4d_stability(exp_ids, labels):
    """Per-matrix MAE vs round number"""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    ci = 0
    for eid, label in zip(exp_ids, labels):
        h = load_history(eid)
        n = h["args"]["n_matrices"]
        for i in range(n):
            rounds = list(range(len(h["cum_mae_history"][i])))
            ax.plot(rounds, h["cum_mae_history"][i],
                    label=f'{label} M{i}', color=colors[ci % 10], linewidth=1.5)
            ci += 1
    ax.set_xlabel("Round")
    ax.set_ylabel("Cumulative MAE")
    ax.set_title("Phase 4D: Long-Run Stability")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "phase4d_stability.png"), dpi=150)
    print(f"Saved phase4d_stability.png")
    plt.close()


def plot_4e_stress(exp_id):
    """Per-matrix MAE vs round for combined stress test"""
    h = load_history(exp_id)
    fig, ax = plt.subplots(figsize=(10, 5))
    n = h["args"]["n_matrices"]
    for i in range(n):
        rounds = list(range(len(h["cum_mae_history"][i])))
        ax.plot(rounds, h["cum_mae_history"][i], label=f'Matrix {i}', linewidth=1.5)
    ax.set_xlabel("Round")
    ax.set_ylabel("Cumulative MAE")
    ax.set_title("Phase 4E: Combined Stress Test")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "phase4e_stress.png"), dpi=150)
    print(f"Saved phase4e_stress.png")
    plt.close()


if __name__ == "__main__":
    # This will be called with specific arguments after experiments complete
    print("Plot script loaded. Call individual plot functions as needed.")
