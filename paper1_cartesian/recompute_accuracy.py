"""
Recompute bucket accuracy from saved checkpoints.

The run_wide_volume.py accuracy numbers were wrong (~12% across the board)
because the bucket accuracy functions compared W_readout against W_intended
values that had drifted from the quantisation grid during continual updates.

Fix: snap BOTH W_readout and W_intended to the quantisation grid before
comparing. This gives the correct bucket accuracy.

Also recomputes accuracy for quantisation experiment checkpoints for
consistency.

Usage:
    python3 recompute_accuracy.py
"""

import torch
import numpy as np
import os
import csv
import glob

# ── Quantisation grids ───────────────────────────────────────────────────────
LEVELS_4BIT = np.linspace(-1, 1, 16)
LEVELS_TERNARY = np.array([-1.0, 0.0, 1.0])


def snap_to_levels(W, levels):
    """Snap each value in W to the nearest level."""
    W_np = W.numpy() if isinstance(W, torch.Tensor) else W
    diffs = np.abs(W_np[..., None] - levels)
    return levels[np.argmin(diffs, axis=-1)]


def bucket_accuracy_4bit(W_readout, W_intended):
    """Snap both readout and intended to nearest 4-bit level, compare."""
    r = snap_to_levels(W_readout, LEVELS_4BIT)
    i = snap_to_levels(W_intended, LEVELS_4BIT)
    return float((r == i).mean())


def bucket_accuracy_ternary(W_readout, W_intended):
    """Classify both readout and intended into {-1, 0, +1} at ±0.5, compare."""
    def classify(W):
        W_np = W.numpy() if isinstance(W, torch.Tensor) else W
        return np.where(W_np > 0.5, 1.0, np.where(W_np < -0.5, -1.0, 0.0))
    r = classify(W_readout)
    i = classify(W_intended)
    return float((r == i).mean())


def process_checkpoint(ckpt_path):
    """Process a single checkpoint file. Returns dict of results or None."""
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"  SKIP {ckpt_path}: {e}")
        return None

    # Need both W_readouts and W_intendeds
    W_readouts = ckpt.get("W_readouts")
    W_intendeds = ckpt.get("W_intendeds")

    # Some checkpoints use singular form
    if W_readouts is None and "W_readout" in ckpt:
        W_readouts = [ckpt["W_readout"]]
    if W_intendeds is None and "W_intended" in ckpt:
        W_intendeds = [ckpt["W_intended"]]

    if W_readouts is None or W_intendeds is None:
        return None

    if len(W_readouts) != len(W_intendeds):
        print(f"  SKIP {ckpt_path}: mismatched lengths {len(W_readouts)} vs {len(W_intendeds)}")
        return None

    exp_id = ckpt.get("exp_id", os.path.basename(ckpt_path).replace("_checkpoint.pt", ""))
    matrix_size = ckpt.get("matrix_size", W_readouts[0].shape[0])
    N = len(W_readouts)

    per_matrix = []
    for i in range(N):
        Wr = W_readouts[i]
        Wi = W_intendeds[i]
        mae = float((Wr - Wi).abs().mean())
        acc_4bit = bucket_accuracy_4bit(Wr, Wi)
        acc_ternary = bucket_accuracy_ternary(Wr, Wi)
        per_matrix.append({
            "matrix_idx": i,
            "mae": mae,
            "acc_4bit": acc_4bit,
            "acc_ternary": acc_ternary,
        })

    worst_mae = max(m["mae"] for m in per_matrix)
    worst_4bit = min(m["acc_4bit"] for m in per_matrix)
    worst_ternary = min(m["acc_ternary"] for m in per_matrix)
    mean_4bit = np.mean([m["acc_4bit"] for m in per_matrix])
    mean_ternary = np.mean([m["acc_ternary"] for m in per_matrix])

    return {
        "exp_id": exp_id,
        "matrix_size": matrix_size,
        "N": N,
        "worst_mae": worst_mae,
        "worst_4bit_acc": worst_4bit,
        "mean_4bit_acc": mean_4bit,
        "worst_ternary_acc": worst_ternary,
        "mean_ternary_acc": mean_ternary,
        "per_matrix": per_matrix,
        "nx": ckpt.get("nx"),
        "ny": ckpt.get("ny"),
        "nz": ckpt.get("nz"),
        "quant_mode": ckpt.get("quant_mode"),
        "fourbit": ckpt.get("fourbit"),
    }


def process_directory(ckpt_dir, label):
    """Process all checkpoints in a directory."""
    patterns = [
        os.path.join(ckpt_dir, "*_checkpoint.pt"),
        os.path.join(ckpt_dir, "checkpoints", "*_checkpoint.pt"),
    ]
    paths = []
    for pat in patterns:
        paths.extend(glob.glob(pat))
    paths = sorted(set(paths))

    if not paths:
        print(f"\n  No checkpoints found in {ckpt_dir}")
        return []

    print(f"\n{'='*70}")
    print(f"  {label}: {len(paths)} checkpoints")
    print(f"{'='*70}")

    results = []
    for path in paths:
        r = process_checkpoint(path)
        if r is not None:
            results.append(r)
            basename = os.path.basename(path).replace("_checkpoint.pt", "")
            print(f"  {basename:12s} | {r['matrix_size']:>3d}×{r['matrix_size']:<3d} | N={r['N']} | "
                  f"MAE={r['worst_mae']:.4f} | 4bit={r['worst_4bit_acc']*100:5.1f}% | "
                  f"ternary={r['worst_ternary_acc']*100:5.1f}%")

    return results


def write_csv(results, csv_path):
    """Write results to CSV."""
    if not results:
        return
    fieldnames = ["exp_id", "matrix_size", "N", "worst_mae",
                  "worst_4bit_acc", "mean_4bit_acc",
                  "worst_ternary_acc", "mean_ternary_acc"]
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"  Saved {csv_path}")


def generate_figures(wv_results):
    """Regenerate accuracy figures with corrected numbers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_dir = "results/wide_volume"

    # ── Figure 1: 4-bit accuracy vs matrix size (Group 3 experiments) ────
    g3 = [r for r in wv_results if r["exp_id"].startswith("WV-3")]
    g3.sort(key=lambda r: r["matrix_size"])

    if g3:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        sizes = [r["matrix_size"] for r in g3]
        accs_4bit = [r["worst_4bit_acc"] * 100 for r in g3]
        accs_ternary = [r["worst_ternary_acc"] * 100 for r in g3]

        ax.plot(sizes, accs_4bit, "o-", color="steelblue", markersize=10,
                label="4-bit (wide 256×256×32)")
        ax.plot(sizes, accs_ternary, "s--", color="coral", markersize=10,
                label="Ternary (wide 256×256×32)")

        # Cubic reference (from quantisation experiments)
        cubic_4bit = {16: 95.3, 32: 85.0, 64: 75.0, 128: 69.0}
        cubic_sizes = sorted(cubic_4bit.keys())
        cubic_accs = [cubic_4bit[s] for s in cubic_sizes]
        ax.plot(cubic_sizes, cubic_accs, "^:", color="gray", markersize=8,
                label="4-bit (cubic 128³)", alpha=0.7)

        ax.set_xlabel("Matrix Size (N×N)")
        ax.set_ylabel("Bucket Accuracy (%)")
        ax.set_title("4-bit Accuracy vs Matrix Size: Wide Volume vs Cubic\n(corrected)")
        ax.axhline(95, color="green", linestyle=":", alpha=0.4, label="95% target")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes])

        for i, s in enumerate(sizes):
            ax.annotate(f"{accs_4bit[i]:.1f}%", (s, accs_4bit[i]),
                        textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9)

        path = os.path.join(results_dir, "4bit_accuracy_vs_matrix_size_corrected.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved {path}")

    # ── Figure 2: Combined frontier (Paper 1 candidate) ─────────────────
    if g3:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        ax.plot(sizes, accs_4bit, "o-", color="steelblue", markersize=12, linewidth=2,
                label="4-bit accuracy (wide volume)")
        ax.plot(sizes, accs_ternary, "s-", color="coral", markersize=12, linewidth=2,
                label="Ternary accuracy (wide volume)")
        ax.axhline(95, color="green", linestyle=":", alpha=0.5, linewidth=1.5,
                   label="95% threshold")

        for i, s in enumerate(sizes):
            ax.annotate(f"{accs_4bit[i]:.1f}%", (s, accs_4bit[i]),
                        textcoords="offset points", xytext=(0, 14), ha="center",
                        fontsize=10, fontweight="bold")
            ax.annotate(f"{accs_ternary[i]:.1f}%", (s, accs_ternary[i]),
                        textcoords="offset points", xytext=(0, -18), ha="center",
                        fontsize=9, color="coral")

        ax.set_xlabel("Matrix Size (N×N)", fontsize=12)
        ax.set_ylabel("Bucket Accuracy (%)", fontsize=12)
        ax.set_title("Quantised Weight Precision in Wide Volume (256×256×32)\n"
                     "N=2, 5° spacing, 50 rounds continual updates (corrected)",
                     fontsize=13)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes])
        ax.set_ylim(0, 105)
        fig.tight_layout()

        path = os.path.join(results_dir, "combined_frontier_wide_corrected.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"  Saved {path}")

    # ── Figure 3: Group 6 headline ──────────────────────────────────────
    g6 = [r for r in wv_results if r["exp_id"].startswith("WV-6")]
    if g6:
        print(f"\n  Group 6 corrected results:")
        for r in g6:
            print(f"    {r['exp_id']}: 4bit={r['worst_4bit_acc']*100:.1f}%, "
                  f"ternary={r['worst_ternary_acc']*100:.1f}%, MAE={r['worst_mae']:.4f}")


def main():
    print("Recomputing bucket accuracy from saved checkpoints")
    print("=" * 70)

    # ── Wide volume checkpoints ──────────────────────────────────────────
    wv_results = process_directory("results/wide_volume", "Wide Volume Experiments")
    if wv_results:
        write_csv(wv_results, "results/wide_volume/corrected_accuracy.csv")

    # ── Quantisation checkpoints ─────────────────────────────────────────
    q_results = process_directory("results/quantisation", "Quantisation Experiments")
    if q_results:
        write_csv(q_results, "results/quantisation/corrected_accuracy.csv")

    # ── Generate corrected figures ───────────────────────────────────────
    print(f"\n{'='*70}")
    print("  Generating corrected figures")
    print(f"{'='*70}")
    generate_figures(wv_results)

    # ── Summary table ────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  SUMMARY: Key experiments")
    print(f"{'='*70}")

    # Group 3 (4-bit scaling)
    g3 = sorted([r for r in wv_results if r["exp_id"].startswith("WV-3")],
                key=lambda r: r["matrix_size"])
    if g3:
        print("\n  Group 3: 4-bit Scaling in Wide Volume (256×256×32)")
        print(f"  {'exp_id':8s} | {'matrix':>7s} | {'MAE':>7s} | {'4-bit':>7s} | {'ternary':>7s}")
        print(f"  {'-'*8} | {'-'*7} | {'-'*7} | {'-'*7} | {'-'*7}")
        for r in g3:
            print(f"  {r['exp_id']:8s} | {r['matrix_size']:>3d}×{r['matrix_size']:<3d} | "
                  f"{r['worst_mae']:.4f}  | {r['worst_4bit_acc']*100:5.1f}% | "
                  f"{r['worst_ternary_acc']*100:5.1f}%")

    # Group 4 (N scaling)
    g4 = sorted([r for r in wv_results if r["exp_id"].startswith("WV-4")],
                key=lambda r: r["N"])
    if g4:
        print("\n  Group 4: N Scaling (32×32, 256×256×32)")
        print(f"  {'exp_id':8s} | {'N':>3s} | {'MAE':>7s} | {'4-bit':>7s} | {'ternary':>7s}")
        print(f"  {'-'*8} | {'-'*3} | {'-'*7} | {'-'*7} | {'-'*7}")
        for r in g4:
            print(f"  {r['exp_id']:8s} | {r['N']:>3d} | "
                  f"{r['worst_mae']:.4f}  | {r['worst_4bit_acc']*100:5.1f}% | "
                  f"{r['worst_ternary_acc']*100:5.1f}%")

    # Group 6 (headline)
    g6 = [r for r in wv_results if r["exp_id"].startswith("WV-6")]
    if g6:
        print("\n  Group 6: Large Matrix 4-bit (128×128, N=4)")
        for r in g6:
            print(f"  {r['exp_id']}: 4-bit={r['worst_4bit_acc']*100:.1f}%, "
                  f"ternary={r['worst_ternary_acc']*100:.1f}%, MAE={r['worst_mae']:.4f}")

    # Quantisation comparison
    q_4bit = sorted([r for r in q_results if r.get("quant_mode") == "4bit"],
                    key=lambda r: r["matrix_size"])
    if q_4bit:
        print("\n  Quantisation Experiments (cubic 128³, recomputed)")
        print(f"  {'exp_id':12s} | {'matrix':>7s} | {'MAE':>7s} | {'4-bit':>7s} | {'ternary':>7s}")
        print(f"  {'-'*12} | {'-'*7} | {'-'*7} | {'-'*7} | {'-'*7}")
        for r in q_4bit:
            print(f"  {r['exp_id']:12s} | {r['matrix_size']:>3d}×{r['matrix_size']:<3d} | "
                  f"{r['worst_mae']:.4f}  | {r['worst_4bit_acc']*100:5.1f}% | "
                  f"{r['worst_ternary_acc']*100:5.1f}%")

    print(f"\n{'='*70}")
    print("  Done.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
