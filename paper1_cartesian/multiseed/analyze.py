"""
analyze.py — Statistical summary for the multi-seed replication.

Robust to partial data: only processes runs whose config.json exists, so it can
be run at an intermediate milestone and again at the end. Writes summary.md.

Covers:
  - GPU-nondeterminism floor: fresh fu6a_seed_42 vs the committed FU-6A checkpoint
    (same seed, full 200-round worst_mae trajectory) -> mean/max abs diff.
  - FU-6A 5-seed: final worst/mean MAE per seed, across-seed mean/std,
    worst_mae at rounds 50/100/150/200, and per-seed linear drift slope (+95% CI).
  - N-scaling: N=2 vs N=4 worst/mean MAE per seed at round 50, across-seed mean+/-std,
    Welch's t-test on mean_mae and Cohen's d, and per-seed separation check.
"""
import os
import sys
import glob
import json
import numpy as np
import torch
from scipy import stats

ROOT = os.environ.get("MULTISEED_ROOT", os.path.dirname(os.path.abspath(__file__)))
CML = os.environ.get(
    "PAPER1_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXISTING_FU6A = os.path.join(CML, "results/followup/checkpoints/FU-6A_checkpoint.pt")

L = []  # output lines


def w(s=""):
    L.append(s)


def load_run(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    pr = np.genfromtxt(os.path.join(d, "per_round.csv"), delimiter=",", names=True)
    return cfg, pr


def fmt(x, p=6):
    return f"{x:.{p}f}"


# ── GPU-nondeterminism floor ─────────────────────────────────────────────────
def floor_section():
    w("## GPU-Nondeterminism Floor (Step 1)\n")
    fresh_dir = os.path.join(ROOT, "fu6a_seed_42")
    if not os.path.exists(os.path.join(fresh_dir, "checkpoint.pt")):
        w("_fu6a_seed_42 not yet complete — floor pending._\n")
        return None
    if not os.path.exists(EXISTING_FU6A):
        w("_Committed FU-6A checkpoint not found._\n")
        return None
    fresh = np.array(torch.load(os.path.join(fresh_dir, "checkpoint.pt"),
                                map_location="cpu", weights_only=False)["worst_traj"])
    ex = np.array(torch.load(EXISTING_FU6A, map_location="cpu",
                             weights_only=False)["cum_mae_history"]).max(axis=0)
    n = min(len(fresh), len(ex))
    diff = np.abs(fresh[:n] - ex[:n])
    w("Same-seed (42) comparison: fresh wrapper run vs the committed FU-6A "
      "checkpoint, over the full %d-round worst_mae trajectory.\n" % n)
    w(f"- mean abs diff = **{diff.mean():.3e}**")
    w(f"- max  abs diff = **{diff.max():.3e}**  (at round {int(diff.argmax())})")
    w(f"- final-round (r{n-1}) abs diff = {diff[-1]:.3e}")
    if diff.max() == 0:
        w("\n**Floor = 0.0**: on this hardware/op-set the pipeline is bit-reproducible "
          "at fixed seed (BPM is FFT-based; no nondeterministic cudnn kernels are hit). "
          "Therefore all across-seed spread below is attributable to the seed "
          "(weight init + update schedule), not numerical noise.\n")
    else:
        w(f"\n**Floor ≈ {diff.mean():.2e} mean / {diff.max():.2e} max MAE** of same-seed "
          "run-to-run variation. Across-seed deviations should be judged against this.\n")
    return diff


# ── FU-6A 5-seed ─────────────────────────────────────────────────────────────
def fu6a_section(floor_diff):
    w("## FU-6A — 200-Round Stability (Claim 1)\n")
    dirs = sorted(glob.glob(os.path.join(ROOT, "fu6a_seed_*")))
    runs = []
    for d in dirs:
        if os.path.exists(os.path.join(d, "config.json")):
            runs.append((int(d.split("_")[-1]), *load_run(d)))
    runs.sort()
    if not runs:
        w("_No FU-6A runs complete yet._\n")
        return
    w(f"Seeds completed: {[r[0] for r in runs]}  (target: 42,43,44,45,46)\n")

    # per-seed table
    w("| seed | worst_mae@200 | mean_mae@200 | ternary@200 | wall(s) |")
    w("|------|---------------|--------------|-------------|---------|")
    worst_finals, mean_finals = [], []
    for seed, cfg, pr in runs:
        worst_finals.append(cfg["final_worst_mae"])
        mean_finals.append(cfg["final_mean_mae"])
        w(f"| {seed} | {fmt(cfg['final_worst_mae'])} | {fmt(cfg['final_mean_mae'])} "
          f"| {fmt(cfg['final_ternary_acc'],4)} | {cfg['wall_time_s']:.0f} |")
    worst_finals = np.array(worst_finals); mean_finals = np.array(mean_finals)
    w("")
    w(f"**Across-seed worst_mae@200: mean = {worst_finals.mean():.6f}, "
      f"std = {worst_finals.std(ddof=1):.6f}** "
      f"(min {worst_finals.min():.6f}, max {worst_finals.max():.6f})")
    w(f"**Across-seed mean_mae@200:  mean = {mean_finals.mean():.6f}, "
      f"std = {mean_finals.std(ddof=1):.6f}**\n")

    # trajectory at milestones
    w("Per-seed worst_mae at round milestones:\n")
    w("| seed | r50 | r100 | r150 | r200 |")
    w("|------|-----|------|------|------|")
    for seed, cfg, pr in runs:
        worst = pr["worst_mae"]
        def at(r):
            idx = min(r - 1, len(worst) - 1)
            return fmt(worst[idx])
        w(f"| {seed} | {at(50)} | {at(100)} | {at(150)} | {at(200)} |")
    w("")

    # drift regression
    w("Drift analysis — OLS slope of worst_mae vs round (per seed):\n")
    w("| seed | slope (per round) | slope×200 | p-value | 95% CI | crosses 0? |")
    w("|------|-------------------|-----------|---------|--------|-----------|")
    for seed, cfg, pr in runs:
        worst = pr["worst_mae"]; rounds = pr["round"]
        lr = stats.linregress(rounds, worst)
        df = len(worst) - 2
        tcrit = stats.t.ppf(0.975, df)
        ci_lo = lr.slope - tcrit * lr.stderr
        ci_hi = lr.slope + tcrit * lr.stderr
        crosses = "yes" if (ci_lo <= 0 <= ci_hi) else "NO (sig.)"
        w(f"| {seed} | {lr.slope:.3e} | {lr.slope*200:+.6f} | {lr.pvalue:.3g} "
          f"| [{ci_lo:.2e}, {ci_hi:.2e}] | {crosses} |")
    w("")
    if floor_diff is not None:
        spread = worst_finals.max() - worst_finals.min()
        fl = floor_diff.max()
        w(f"**Floor comparison:** across-seed worst_mae@200 spread = {spread:.3e}; "
          f"same-seed floor (max) = {fl:.3e}. "
          + ("Across-seed spread exceeds the floor — seed choice drives the variance."
             if spread > max(fl, 1e-12) else
             "Across-seed spread is within the floor — variance is negligible.") + "\n")


# ── N-scaling ────────────────────────────────────────────────────────────────
def nscaling_section():
    w("## N-Scaling — N=2 vs N=4 at 50 Rounds (Claim 2)\n")
    def collect(N):
        out = {}
        for d in sorted(glob.glob(os.path.join(ROOT, f"wv_n{N}_seed_*"))):
            if os.path.exists(os.path.join(d, "config.json")):
                seed = int(d.split("_")[-1])
                out[seed] = json.load(open(os.path.join(d, "config.json")))
        return out
    n2, n4 = collect(2), collect(4)
    if not n2 or not n4:
        w(f"_N-scaling incomplete (N=2 seeds {sorted(n2)}, N=4 seeds {sorted(n4)})._\n")
        return
    seeds = sorted(set(n2) & set(n4))
    w(f"Seeds with both N: {seeds}  (target 42,43,44)\n")
    w("| seed | N=2 worst | N=2 mean | N=4 worst | N=4 mean | N=4<N=2 (mean)? |")
    w("|------|-----------|----------|-----------|----------|-----------------|")
    n2_worst, n2_mean, n4_worst, n4_mean = [], [], [], []
    for s in seeds:
        a, b = n2[s], n4[s]
        n2_worst.append(a["final_worst_mae"]); n2_mean.append(a["final_mean_mae"])
        n4_worst.append(b["final_worst_mae"]); n4_mean.append(b["final_mean_mae"])
        better = "yes" if b["final_mean_mae"] < a["final_mean_mae"] else "no"
        w(f"| {s} | {fmt(a['final_worst_mae'])} | {fmt(a['final_mean_mae'])} "
          f"| {fmt(b['final_worst_mae'])} | {fmt(b['final_mean_mae'])} | {better} |")
    n2_mean = np.array(n2_mean); n4_mean = np.array(n4_mean)
    n2_worst = np.array(n2_worst); n4_worst = np.array(n4_worst)
    w("")
    w(f"**N=2 mean_mae across seeds: {n2_mean.mean():.6f} ± {n2_mean.std(ddof=1):.6f}**")
    w(f"**N=4 mean_mae across seeds: {n4_mean.mean():.6f} ± {n4_mean.std(ddof=1):.6f}**")
    w(f"**N=2 worst_mae across seeds: {n2_worst.mean():.6f} ± {n2_worst.std(ddof=1):.6f}**")
    w(f"**N=4 worst_mae across seeds: {n4_worst.mean():.6f} ± {n4_worst.std(ddof=1):.6f}**\n")
    w(f"Original single-seed WV-4 (seed 42): N=2 mean=0.002909, N=4 mean=0.001870.\n")

    # Welch t-test + effect size on mean_mae (unpaired) and paired view
    if len(seeds) >= 2:
        tt = stats.ttest_ind(n4_mean, n2_mean, equal_var=False)
        # Cohen's d (pooled)
        sp = np.sqrt((n2_mean.var(ddof=1) + n4_mean.var(ddof=1)) / 2)
        d = (n2_mean.mean() - n4_mean.mean()) / sp if sp > 0 else float("inf")
        # paired (same seeds)
        tp = stats.ttest_rel(n2_mean, n4_mean)
        w(f"- Welch t-test (N=4 vs N=2 mean_mae): t={tt.statistic:.3f}, "
          f"p={tt.pvalue:.4f} (n={len(seeds)}/group)")
        w(f"- Paired t-test (same seeds): t={tp.statistic:.3f}, p={tp.pvalue:.4f}")
        w(f"- Cohen's d (N=2−N=4) = {d:.2f}")
        sep = all(n4_mean[i] < n2_mean[i] for i in range(len(seeds)))
        w(f"- Per-seed separation: N=4 mean_mae < N=2 mean_mae in "
          f"{sum(n4_mean[i] < n2_mean[i] for i in range(len(seeds)))}/{len(seeds)} seeds"
          + (" (clean separation)" if sep else "") + "\n")


def main():
    w("# Multi-Seed Replication — Statistical Summary\n")
    w(f"_Generated {__import__('datetime').datetime.now().isoformat(timespec='seconds')} "
      "on RTX 4080 SUPER (no CUDA determinism flags; cudnn-default regime)._\n")
    fl = floor_section()
    fu6a_section(fl)
    nscaling_section()
    out = "\n".join(L) + "\n"
    with open(os.path.join(ROOT, "summary.md"), "w") as f:
        f.write(out)
    print(out)


if __name__ == "__main__":
    main()
