"""
Phase 2 plotting: fidelity curves, cross-matrix drift, and encoding convergence.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P2_RESULTS_DIR = os.path.join("results", "phase2")


def plot_phase2_fidelity(update_log=None, single_log=None, two_vol_log=None,
                          save_path=None):
    """Cumulative MAE for W₁ and W₂ over 50 rounds.

    Overlays:
      - Dual-angle W₁ and W₂ (main experiment)
      - Single-matrix baseline (Phase 1 reference)
      - Two-independent-volumes ceiling (W₁ and W₂)
    """
    if update_log is None:
        with open(os.path.join(P2_RESULTS_DIR, "phase2_update_log.json")) as f:
            update_log = json.load(f)
    if single_log is None:
        with open(os.path.join(P2_RESULTS_DIR, "phase2_baseline_single.json")) as f:
            single_log = json.load(f)
    if two_vol_log is None:
        with open(os.path.join(P2_RESULTS_DIR, "phase2_baseline_two_volumes.json")) as f:
            two_vol_log = json.load(f)

    rounds = [e["round"] for e in update_log]

    # Main experiment
    w1_mae = [e["w1"]["cumulative_mae"] for e in update_log]
    w2_mae = [e["w2"]["cumulative_mae"] for e in update_log]

    # Baselines
    single_mae = [e["cumulative_mae"] for e in single_log]
    two_vol_w1 = [e["w1_cumulative_mae"] for e in two_vol_log]
    two_vol_w2 = [e["w2_cumulative_mae"] for e in two_vol_log]

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))

    # Main experiment
    ax.plot(rounds, w1_mae, "b-", linewidth=2, label="Dual-angle W₁")
    ax.plot(rounds, w2_mae, "r-", linewidth=2, label="Dual-angle W₂")

    # Single-matrix baseline
    ax.plot(rounds, single_mae, "g--", linewidth=1.5,
            label="Single matrix (baseline)")

    # Two-volume ceiling
    ax.plot(rounds, two_vol_w1, "b:", linewidth=1.5, alpha=0.6,
            label="Independent V₁ (ceiling)")
    ax.plot(rounds, two_vol_w2, "r:", linewidth=1.5, alpha=0.6,
            label="Independent V₂ (ceiling)")

    # Success threshold
    ax.axhline(y=0.05, color="k", linestyle="--", alpha=0.3, label="MAE = 0.05 threshold")

    ax.set_xlabel("Update Round", fontsize=12)
    ax.set_ylabel("Cumulative MAE (all weights vs intended)", fontsize=12)
    ax.set_title("Phase 2: Angle-Multiplexed Continual Learning — Cumulative Drift",
                 fontsize=14)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(rounds))
    ax.set_ylim(bottom=0)

    if save_path is None:
        os.makedirs(P2_RESULTS_DIR, exist_ok=True)
        save_path = os.path.join(P2_RESULTS_DIR, "phase2_fidelity_curves.png")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved fidelity curves to {save_path}")


def plot_phase2_cross_drift(update_log=None, save_path=None):
    """Per-round cross-matrix drift: how much updating one matrix disturbs the other."""
    if update_log is None:
        with open(os.path.join(P2_RESULTS_DIR, "phase2_update_log.json")) as f:
            update_log = json.load(f)

    rounds = [e["round"] for e in update_log]
    w2_drift = [e["cross_drift"]["w2_drift_during_w1_update"] for e in update_log]
    w1_drift = [e["cross_drift"]["w1_drift_during_w2_update"] for e in update_log]

    # Also plot within-matrix drift for comparison
    w1_within = [e["w1"]["preservation_fidelity_mae"] for e in update_log]
    w2_within = [e["w2"]["preservation_fidelity_mae"] for e in update_log]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

    # Top: cross-matrix drift
    ax1.plot(rounds, w2_drift, "r-", linewidth=1.5,
             label="W₂ drift during W₁ update (cross)")
    ax1.plot(rounds, w1_drift, "b-", linewidth=1.5,
             label="W₁ drift during W₂ update (cross)")
    ax1.set_ylabel("Cross-matrix drift (MAE)", fontsize=12)
    ax1.set_title("Phase 2: Cross-Matrix Drift", fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Bottom: cross vs within comparison
    ax2.plot(rounds, w2_drift, "r-", linewidth=1.5, alpha=0.7,
             label="W₂ cross-drift (during W₁ update)")
    ax2.plot(rounds, w2_within, "r--", linewidth=1.5, alpha=0.7,
             label="W₂ within-drift (during W₂ update)")
    ax2.plot(rounds, w1_drift, "b-", linewidth=1.5, alpha=0.7,
             label="W₁ cross-drift (during W₂ update)")
    ax2.plot(rounds, w1_within, "b--", linewidth=1.5, alpha=0.7,
             label="W₁ within-drift (during W₁ update)")
    ax2.set_xlabel("Update Round", fontsize=12)
    ax2.set_ylabel("Drift (MAE)", fontsize=12)
    ax2.set_title("Cross-Drift vs Within-Drift Comparison", fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    if save_path is None:
        os.makedirs(P2_RESULTS_DIR, exist_ok=True)
        save_path = os.path.join(P2_RESULTS_DIR, "phase2_cross_drift.png")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved cross-drift plot to {save_path}")


def plot_phase2_encoding(encoding_data=None, save_path=None):
    """Dual encoding convergence: W₁ single-angle, then W₂ joint encoding."""
    if encoding_data is None:
        with open(os.path.join(P2_RESULTS_DIR, "phase2_dual_encoding.json")) as f:
            encoding_data = json.load(f)

    w1_loss = encoding_data["w1_loss_curve"]
    w2_curves = encoding_data["w2_joint_loss_curves"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: W₁ encoding
    ax1.plot(w1_loss, "b-", linewidth=1)
    ax1.set_xlabel("Iteration", fontsize=12)
    ax1.set_ylabel("MSE Loss", fontsize=12)
    ax1.set_title(f"W₁ Encoding at θ₁={encoding_data['theta1_deg']:.1f}°", fontsize=13)
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)

    # Right: W₂ joint encoding
    ax2.plot(w2_curves["total"], "k-", linewidth=1.5, label="Total loss")
    ax2.plot(w2_curves["w2"], "r-", linewidth=1, alpha=0.8, label="W₂ encoding loss")
    ax2.plot(w2_curves["w1_preserve"], "b--", linewidth=1, alpha=0.8,
             label="W₁ preservation loss")
    ax2.set_xlabel("Iteration", fontsize=12)
    ax2.set_ylabel("MSE Loss", fontsize=12)
    ax2.set_title(f"W₂ Joint Encoding at θ₂={encoding_data['theta2_deg']:.1f}° "
                  f"(preserving W₁)", fontsize=13)
    ax2.set_yscale("log")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    # Annotate final MAEs
    fig.suptitle(
        f"Final MAE — W₁: {encoding_data['w1_final_mae']:.4f}, "
        f"W₂: {encoding_data['w2_final_mae']:.4f}",
        fontsize=11, y=0.02)

    if save_path is None:
        os.makedirs(P2_RESULTS_DIR, exist_ok=True)
        save_path = os.path.join(P2_RESULTS_DIR, "phase2_encoding.png")

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved encoding convergence to {save_path}")
