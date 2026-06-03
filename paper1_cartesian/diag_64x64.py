"""
Diagnostic: 64×64 weight matrix (4096 weights) at 128³ volume.
Overparameterisation ratio ~250:1 (vs ~4000:1 for 16×16).
50 rounds, k=5, Δn=0.05, W_intended preservation target.
"""

import torch
import json
import os
import time
import config
from encoding import encode_matrix, create_volume
from update import targeted_update
from bpm import bpm_forward, readout_weights

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM_ROUNDS = 50
K = 5
SEED = 42
DN = 0.05
ROWS = 64
COLS = 64
RESULTS_DIR = "results/64x64"


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    config.DN_MAX = DN
    config.WEIGHT_ROWS = ROWS
    config.WEIGHT_COLS = COLS
    config.NUM_WEIGHTS = ROWS * COLS
    import update as update_mod
    update_mod.DN_MAX = DN

    torch.manual_seed(SEED)
    device = config.DEVICE

    W0 = torch.rand(ROWS, COLS, device=device) * 2 - 1
    num_weights = ROWS * COLS
    num_voxels = config.NX * config.NY * config.NZ
    ratio = num_voxels / num_weights

    print(f"Weight matrix: {ROWS}×{COLS} = {num_weights} weights")
    print(f"Voxel volume:  {config.NX}×{config.NY}×{config.NZ} = {num_voxels} voxels")
    print(f"Overparameterisation ratio: {ratio:.0f}:1")
    print()

    # Encode — pass rows/cols through to readout
    print("Encoding initial matrix...")
    V, rb, rs, lc = encode_matrix(W0, verbose=True, max_iter=5000)

    with torch.no_grad():
        E = bpm_forward(V)
        W_read = readout_weights(E, rb, rs, rows=ROWS, cols=COLS)
        enc_mae = (W_read - W0).abs().mean().item()
    print(f"Initial readout MAE: {enc_mae:.4f}\n")

    # Continual updates with W_intended preservation
    W_intended = W0.clone().to(device)
    log = []

    print(f"Running {NUM_ROUNDS} update rounds (k={K})...")
    for t in range(NUM_ROUNDS):
        t0 = time.time()

        all_pos = [(r, c) for r in range(ROWS) for c in range(COLS)]
        perm = torch.randperm(len(all_pos))[:K]
        changed = [all_pos[p] for p in perm]
        new_vals = torch.rand(K, device=device) * 2 - 1

        # Use W_intended as preservation target
        V, metrics = targeted_update(
            V, changed, new_vals, W_intended, rb, rs, verbose=False
        )

        for i, (r, c) in enumerate(changed):
            W_intended[r, c] = new_vals[i]

        with torch.no_grad():
            E = bpm_forward(V)
            W_now = readout_weights(E, rb, rs, rows=ROWS, cols=COLS)
            cum_mae = (W_now - W_intended).abs().mean().item()
            max_err = (W_now - W_intended).abs().max().item()

        elapsed = time.time() - t0
        log.append({
            "round": t,
            "cum_mae": cum_mae,
            "max_err": max_err,
            "update_fidelity": metrics["update_fidelity_mae"],
            "preservation_mae": metrics["preservation_fidelity_mae"],
            "max_drift": metrics["max_single_weight_drift"],
            "elapsed": elapsed,
        })

        if t % 10 == 0 or t == NUM_ROUNDS - 1:
            print(f"  Round {t:3d} | cum MAE: {cum_mae:.4f} | max err: {max_err:.4f} | "
                  f"upd fid: {metrics['update_fidelity_mae']:.4f} | "
                  f"pres: {metrics['preservation_fidelity_mae']:.4f} | {elapsed:.1f}s")

    with open(os.path.join(RESULTS_DIR, "log.json"), "w") as f:
        json.dump(log, f, indent=2)

    # Load 16×16 intended-target results for comparison
    ref_path = "results/intended_target/log_intended.json"
    ref_log = None
    if os.path.exists(ref_path):
        with open(ref_path) as f:
            ref_log = json.load(f)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    rounds = [e["round"] for e in log]
    ax = axes[0]
    ax.plot(rounds, [e["cum_mae"] for e in log], "b-", linewidth=2,
            label=f"64×64 ({ratio:.0f}:1)")
    if ref_log:
        ax.plot([e["round"] for e in ref_log], [e["cum_mae"] for e in ref_log],
                "g--", linewidth=2, label="16×16 (4000:1)")
    ax.set_xlabel("Update Round")
    ax.set_ylabel("Cumulative MAE")
    ax.set_title("Cumulative Drift — W_intended target")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    ax = axes[1]
    ax.plot(rounds, [e["preservation_mae"] for e in log], "b-", linewidth=1,
            alpha=0.7, label=f"64×64 ({ratio:.0f}:1)")
    if ref_log:
        ax.plot([e["round"] for e in ref_log], [e["preservation_mae"] for e in ref_log],
                "g--", linewidth=1, alpha=0.7, label="16×16 (4000:1)")
    ax.set_xlabel("Update Round")
    ax.set_ylabel("Preservation MAE")
    ax.set_title("Per-Round Preservation Drift")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"64×64 Weight Matrix — {ratio:.0f}:1 Overparameterisation",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "64x64_results.png"), dpi=150)
    plt.close(fig)

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"  64×64 cum MAE @ round {NUM_ROUNDS-1}: {log[-1]['cum_mae']:.4f}")
    if ref_log:
        print(f"  16×16 cum MAE @ round {len(ref_log)-1}: {ref_log[-1]['cum_mae']:.4f}")
    print(f"  Saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
