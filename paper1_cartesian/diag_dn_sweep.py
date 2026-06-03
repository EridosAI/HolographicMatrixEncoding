"""
Diagnostic rerun: sweep Δn to check voxel saturation impact.
Runs 30-round experiments at Δn = 0.005, 0.05, 0.5 with identical seeds.
"""

import torch
import json
import os
import time
import config
from encoding import create_volume, encode_matrix
from update import targeted_update
from baselines import flat_baseline_update, noisy_baseline_update
from bpm import bpm_forward, readout_weights

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM_ROUNDS = 30
K = 5
SEED = 42
DN_VALUES = [0.005, 0.05, 0.5]
RESULTS_DIR = "results/dn_sweep"


def run_single(dn_max: float, num_rounds: int = NUM_ROUNDS):
    """Run one experiment with a specific Δn, return log."""
    # Patch config
    config.DN_MAX = dn_max
    # Also patch the update module's import
    import update as update_mod
    update_mod.DN_MAX = dn_max

    torch.manual_seed(SEED)
    device = config.DEVICE
    rows, cols = config.WEIGHT_ROWS, config.WEIGHT_COLS

    W0 = torch.rand(rows, cols, device=device) * 2 - 1

    print(f"\n{'='*60}")
    print(f"  Δn = ±{dn_max}")
    print(f"{'='*60}")

    # Encode
    print(f"  Encoding...")
    V, rb, rs, lc = encode_matrix(W0, verbose=False, max_iter=5000)

    with torch.no_grad():
        E = bpm_forward(V)
        W_read = readout_weights(E, rb, rs)
        enc_mae = (W_read - W0).abs().mean().item()
    print(f"  Encoding MAE: {enc_mae:.4f} ({len(lc)} steps) | bias={rb.item():.3f} scale={rs.item():.3f}")

    # Continual updates
    W_intended = W0.clone().to(device)
    W_noisy = W0.clone().cpu()
    W_intended_noisy = W0.clone().cpu()

    log = []
    for t in range(num_rounds):
        t0 = time.time()

        # Same RNG sequence as main experiment
        all_pos = [(r, c) for r in range(rows) for c in range(cols)]
        perm = torch.randperm(len(all_pos))[:K]
        changed = [all_pos[p] for p in perm]
        new_vals = torch.rand(K, device=device) * 2 - 1

        # Crystal
        with torch.no_grad():
            E = bpm_forward(V)
            W_before = readout_weights(E, rb, rs)

        V, metrics = targeted_update(V, changed, new_vals, W_before, rb, rs, verbose=False)

        for i, (r, c) in enumerate(changed):
            W_intended[r, c] = new_vals[i]

        with torch.no_grad():
            E = bpm_forward(V)
            W_now = readout_weights(E, rb, rs)
            cum_mae = (W_now - W_intended).abs().mean().item()

            v = V.detach()
            n0 = config.N0
            at_lo = (v <= n0 - dn_max + 1e-7).float().mean().item()
            at_hi = (v >= n0 + dn_max - 1e-7).float().mean().item()
            at_bound = at_lo + at_hi

            vox_stats = {
                "mean": v.mean().item(), "std": v.std().item(),
                "min": v.min().item(), "max": v.max().item(),
                "at_bound_pct": at_bound * 100,
            }

        # Noisy baseline
        W_noisy, nm = noisy_baseline_update(W_noisy, changed, new_vals.cpu())
        for i, (r, c) in enumerate(changed):
            W_intended_noisy[r, c] = new_vals[i].item()
        cum_mae_noisy = (W_noisy - W_intended_noisy).abs().mean().item()

        elapsed = time.time() - t0

        entry = {
            "round": t,
            "crystal_cum_mae": cum_mae,
            "noisy_cum_mae": cum_mae_noisy,
            "update_fidelity": metrics["update_fidelity_mae"],
            "preservation_mae": metrics["preservation_fidelity_mae"],
            "max_drift": metrics["max_single_weight_drift"],
            "voxel_stats": vox_stats,
            "elapsed": elapsed,
        }
        log.append(entry)

        if t % 10 == 0 or t == num_rounds - 1:
            print(f"  Round {t:3d} | cum MAE: {cum_mae:.4f} | "
                  f"upd fid: {metrics['update_fidelity_mae']:.4f} | "
                  f"bound: {at_bound*100:.1f}% | {elapsed:.1f}s")

    return log


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_logs = {}

    for dn in DN_VALUES:
        log = run_single(dn)
        all_logs[str(dn)] = log

        # Save individual log
        with open(os.path.join(RESULTS_DIR, f"log_dn{dn}.json"), "w") as f:
            json.dump(log, f, indent=2)

    # ── Summary table ────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"{'Δn':>8} | {'Enc MAE':>8} | {'Cum MAE @30':>12} | {'Upd Fid (mean)':>14} | {'Bound %':>8}")
    print("-" * 70)
    for dn in DN_VALUES:
        log = all_logs[str(dn)]
        cum_final = log[-1]["crystal_cum_mae"]
        uf_mean = sum(e["update_fidelity"] for e in log) / len(log)
        bound_final = log[-1]["voxel_stats"]["at_bound_pct"]
        # Get encoding MAE from round 0 context (approximate from first cum_mae)
        print(f"{dn:>8.3f} | {'--':>8} | {cum_final:>12.4f} | {uf_mean:>14.4f} | {bound_final:>7.1f}%")

    # ── Comparison plot ──────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = {"0.005": "blue", "0.05": "orange", "0.5": "green"}

    # 1. Cumulative MAE
    ax = axes[0, 0]
    for dn in DN_VALUES:
        log = all_logs[str(dn)]
        rounds = [e["round"] for e in log]
        mae = [e["crystal_cum_mae"] for e in log]
        ax.plot(rounds, mae, color=colors[str(dn)], linewidth=2, label=f"Δn=±{dn}")
    # Noisy baseline (same for all)
    noisy = [e["noisy_cum_mae"] for e in all_logs[str(DN_VALUES[0])]]
    ax.plot(rounds, noisy, "r:", linewidth=1.5, label="Noisy baseline")
    ax.set_ylabel("Cumulative MAE")
    ax.set_title("Cumulative Drift")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    # 2. Update fidelity per round
    ax = axes[0, 1]
    for dn in DN_VALUES:
        log = all_logs[str(dn)]
        rounds = [e["round"] for e in log]
        uf = [e["update_fidelity"] for e in log]
        ax.plot(rounds, uf, color=colors[str(dn)], linewidth=1, label=f"Δn=±{dn}")
    ax.axhline(0.02, color="black", linestyle="--", alpha=0.5, label="Target (0.02)")
    ax.set_ylabel("Update Fidelity MAE")
    ax.set_title("Update Fidelity (changed weights)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Voxel saturation over rounds
    ax = axes[1, 0]
    for dn in DN_VALUES:
        log = all_logs[str(dn)]
        rounds = [e["round"] for e in log]
        bound = [e["voxel_stats"]["at_bound_pct"] for e in log]
        ax.plot(rounds, bound, color=colors[str(dn)], linewidth=2, label=f"Δn=±{dn}")
    ax.set_xlabel("Update Round")
    ax.set_ylabel("Voxels at bounds (%)")
    ax.set_title("Voxel Saturation")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Per-round preservation drift
    ax = axes[1, 1]
    for dn in DN_VALUES:
        log = all_logs[str(dn)]
        rounds = [e["round"] for e in log]
        pf = [e["preservation_mae"] for e in log]
        ax.plot(rounds, pf, color=colors[str(dn)], linewidth=1, label=f"Δn=±{dn}")
    ax.set_xlabel("Update Round")
    ax.set_ylabel("Preservation MAE")
    ax.set_title("Per-Round Drift (unchanged weights)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle("Δn Sweep Diagnostic — 30 Rounds", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "dn_sweep_comparison.png"), dpi=150)
    plt.close(fig)
    print(f"\nSaved comparison plot to {RESULTS_DIR}/dn_sweep_comparison.png")


if __name__ == "__main__":
    main()
