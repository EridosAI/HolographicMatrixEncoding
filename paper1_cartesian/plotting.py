"""
Generate figures from experiment results.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import RESULTS_DIR


def plot_fidelity_curves(update_log: list[dict] | None = None, save_path: str | None = None):
    """Plot the money plot: cumulative fidelity over update rounds.

    X-axis: update round (1 to T).
    Y-axis: mean absolute error of all weights vs intended current values.
    Lines: crystal vs flat baseline vs noisy baseline.
    """
    if update_log is None:
        log_path = os.path.join(RESULTS_DIR, "update_log.json")
        with open(log_path) as f:
            update_log = json.load(f)

    rounds = [entry["round"] for entry in update_log]
    crystal_mae = [entry["crystal"]["cumulative_fidelity_mae"] for entry in update_log]
    flat_mae = [entry["flat"]["cumulative_fidelity_mae"] for entry in update_log]
    noisy_mae = [entry["noisy"]["cumulative_fidelity_mae"] for entry in update_log]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(rounds, crystal_mae, "b-", linewidth=2, label="Crystal (holographic)")
    ax.plot(rounds, flat_mae, "g--", linewidth=1.5, label="Flat (direct assignment)")
    ax.plot(rounds, noisy_mae, "r:", linewidth=1.5, label="Flat + noise")

    ax.set_xlabel("Update Round", fontsize=12)
    ax.set_ylabel("Cumulative MAE (all weights vs intended)", fontsize=12)
    ax.set_title("Holographic Continual Learning — Cumulative Drift", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(rounds))
    ax.set_ylim(bottom=0)

    if save_path is None:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        save_path = os.path.join(RESULTS_DIR, "fidelity_curves.png")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved fidelity curves to {save_path}")


def plot_encoding_convergence(save_path: str | None = None):
    """Plot the initial encoding convergence curve."""
    conv_path = os.path.join(RESULTS_DIR, "initial_encoding_convergence.json")
    with open(conv_path) as f:
        data = json.load(f)

    losses = data["loss_curve"]

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(losses, "b-", linewidth=1)
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("MSE Loss", fontsize=12)
    ax.set_title("Initial Encoding Convergence", fontsize=14)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    if save_path is None:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        save_path = os.path.join(RESULTS_DIR, "encoding_convergence.png")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved encoding convergence plot to {save_path}")


def plot_per_round_drift(update_log: list[dict] | None = None, save_path: str | None = None):
    """Plot per-round preservation drift (local, not cumulative)."""
    if update_log is None:
        log_path = os.path.join(RESULTS_DIR, "update_log.json")
        with open(log_path) as f:
            update_log = json.load(f)

    rounds = [e["round"] for e in update_log]
    crystal_drift = [e["crystal"]["preservation_fidelity_mae"] for e in update_log]
    crystal_max = [e["crystal"]["max_single_weight_drift"] for e in update_log]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.plot(rounds, crystal_drift, "b-", linewidth=1, label="Mean drift (unchanged weights)")
    ax1.set_ylabel("Per-round preservation MAE", fontsize=12)
    ax1.set_title("Per-Round Drift on Unchanged Weights", fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(rounds, crystal_max, "r-", linewidth=1, label="Max single-weight drift")
    ax2.set_xlabel("Update Round", fontsize=12)
    ax2.set_ylabel("Max drift", fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    if save_path is None:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        save_path = os.path.join(RESULTS_DIR, "per_round_drift.png")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved per-round drift plot to {save_path}")
