"""
Diagnostic: compare preservation target = W_readout vs W_intended.
50 rounds, Δn=0.05, same seed.
"""

import torch
import json
import os
import time
import config
from encoding import encode_matrix
from update import targeted_update
from baselines import noisy_baseline_update
from bpm import bpm_forward, readout_weights

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM_ROUNDS = 30
K = 5
SEED = 42
DN = 0.05
RESULTS_DIR = "results/intended_target"


def run_variant(use_intended: bool, label: str):
    """Run experiment. If use_intended=True, preservation target is W_intended."""
    config.DN_MAX = DN
    import update as update_mod
    update_mod.DN_MAX = DN

    torch.manual_seed(SEED)
    device = config.DEVICE
    rows, cols = config.WEIGHT_ROWS, config.WEIGHT_COLS

    W0 = torch.rand(rows, cols, device=device) * 2 - 1

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    V, rb, rs, lc = encode_matrix(W0, verbose=False, max_iter=5000)

    with torch.no_grad():
        E = bpm_forward(V)
        W_read = readout_weights(E, rb, rs)
        enc_mae = (W_read - W0).abs().mean().item()
    print(f"  Encoding MAE: {enc_mae:.4f}")

    W_intended = W0.clone().to(device)
    log = []

    for t in range(NUM_ROUNDS):
        t0 = time.time()

        all_pos = [(r, c) for r in range(rows) for c in range(cols)]
        perm = torch.randperm(len(all_pos))[:K]
        changed = [all_pos[p] for p in perm]
        new_vals = torch.rand(K, device=device) * 2 - 1

        # Read current state
        with torch.no_grad():
            E = bpm_forward(V)
            W_current = readout_weights(E, rb, rs)

        # Choose preservation target
        if use_intended:
            # Build full target: intended values for unchanged, new values for changed
            W_preserve_target = W_intended.clone()
        else:
            # Original behaviour: preserve current readout
            W_preserve_target = W_current.clone()

        V, metrics = targeted_update(
            V, changed, new_vals, W_preserve_target, rb, rs, verbose=False
        )

        for i, (r, c) in enumerate(changed):
            W_intended[r, c] = new_vals[i]

        with torch.no_grad():
            E = bpm_forward(V)
            W_now = readout_weights(E, rb, rs)
            cum_mae = (W_now - W_intended).abs().mean().item()
            max_err = (W_now - W_intended).abs().max().item()

        elapsed = time.time() - t0
        log.append({
            "round": t,
            "cum_mae": cum_mae,
            "max_err": max_err,
            "update_fidelity": metrics["update_fidelity_mae"],
            "preservation_mae": metrics["preservation_fidelity_mae"],
            "elapsed": elapsed,
        })

        if t % 10 == 0 or t == NUM_ROUNDS - 1:
            print(f"  Round {t:3d} | cum MAE: {cum_mae:.4f} | "
                  f"upd fid: {metrics['update_fidelity_mae']:.4f} | "
                  f"pres: {metrics['preservation_fidelity_mae']:.4f} | {elapsed:.1f}s")

    return log


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    log_readout = run_variant(use_intended=False, label="Preserve = W_readout (original)")
    log_intended = run_variant(use_intended=True, label="Preserve = W_intended (ground truth)")

    for name, log in [("readout", log_readout), ("intended", log_intended)]:
        with open(os.path.join(RESULTS_DIR, f"log_{name}.json"), "w") as f:
            json.dump(log, f, indent=2)

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY @ round 49")
    print(f"{'='*60}")
    print(f"  W_readout target:  cum MAE = {log_readout[-1]['cum_mae']:.4f}")
    print(f"  W_intended target: cum MAE = {log_intended[-1]['cum_mae']:.4f}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    rounds_r = [e["round"] for e in log_readout]
    rounds_i = [e["round"] for e in log_intended]

    # Cumulative MAE
    ax = axes[0]
    ax.plot(rounds_r, [e["cum_mae"] for e in log_readout],
            "b-", linewidth=2, label="Preserve = W_readout")
    ax.plot(rounds_i, [e["cum_mae"] for e in log_intended],
            "g-", linewidth=2, label="Preserve = W_intended")
    ax.set_xlabel("Update Round")
    ax.set_ylabel("Cumulative MAE")
    ax.set_title("Cumulative Drift (Δn=±0.05)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    # Per-round preservation drift
    ax = axes[1]
    ax.plot(rounds_r, [e["preservation_mae"] for e in log_readout],
            "b-", linewidth=1, alpha=0.7, label="Preserve = W_readout")
    ax.plot(rounds_i, [e["preservation_mae"] for e in log_intended],
            "g-", linewidth=1, alpha=0.7, label="Preserve = W_intended")
    ax.set_xlabel("Update Round")
    ax.set_ylabel("Preservation MAE")
    ax.set_title("Per-Round Preservation Drift")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle("Preservation Target: Readout vs Intended", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "intended_vs_readout.png"), dpi=150)
    plt.close(fig)
    print(f"\nSaved plot to {RESULTS_DIR}/intended_vs_readout.png")


if __name__ == "__main__":
    main()
