"""
fu6b_analyze.py — Phase C2/C3/C5 for the FU-6B (128x128 N=4 4-bit) three-seed replication.
Computes across-seed stats + per-seed drift, applies the headline decision rule,
writes fu6b_three_seed_summary.md, and renders fig_128_multiseed_trajectory.png.
"""
import os, glob, json
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("MULTISEED_ROOT", os.path.dirname(os.path.abspath(__file__)))
SEEDS = [42, 43, 44]

runs = {}
for s in SEEDS:
    d = os.path.join(ROOT, f"fu6b_seed_{s}")
    cfg = json.load(open(os.path.join(d, "config.json")))
    pr = np.genfromtxt(os.path.join(d, "per_round.csv"), delimiter=",", names=True)
    runs[s] = (cfg, pr)

L = []
def w(x=""): L.append(x)

w("# FU-6B Three-Seed Replication Summary (128×128, N=4, 4-bit, 200 rounds)\n")
w(f"_Seeds {SEEDS}; RTX 4080 SUPER; no CUDA determinism flags. seed 42 = committed "
  "checkpoint (reproduce-check confirmed bit-identical); 43, 44 = fresh runs._\n")

acc4 = np.array([runs[s][0]["final_4bit_acc"] for s in SEEDS])
worst = np.array([runs[s][0]["final_worst_mae"] for s in SEEDS])
tern = np.array([runs[s][0]["final_ternary_acc"] for s in SEEDS])
mean_mae = np.array([runs[s][0]["final_mean_mae"] for s in SEEDS])

w("## Per-seed final metrics (round 200)\n")
w("| seed | 4-bit acc | worst MAE | ternary acc | mean MAE |")
w("|------|-----------|-----------|-------------|----------|")
for i, s in enumerate(SEEDS):
    w(f"| {s} | {acc4[i]*100:.2f}% | {worst[i]:.6f} | {tern[i]*100:.2f}% | {mean_mae[i]:.6f} |")
w("")
def ms(a): return f"{a.mean():.6f} ± {a.std(ddof=1):.6f}"
w(f"**4-bit accuracy: {acc4.mean()*100:.2f}% ± {acc4.std(ddof=1)*100:.2f}%** "
  f"(min {acc4.min()*100:.2f}%, max {acc4.max()*100:.2f}%)")
w(f"**Worst-case MAE: {ms(worst)}**")
w(f"**Ternary accuracy: {tern.mean()*100:.2f}% ± {tern.std(ddof=1)*100:.2f}%**")
w(f"**Mean MAE: {ms(mean_mae)}**\n")
w(f"Original single-seed (seed 42, committed): 4-bit 95.65%, worst 0.031046.\n")

# Drift per seed
w("## Drift analysis — OLS slope of worst_mae vs round (per seed)\n")
w("| seed | slope/round | slope×200 | p-value | 95% CI | crosses 0? | sign |")
w("|------|-------------|-----------|---------|--------|-----------|------|")
slopes, signs, cross = [], [], []
for s in SEEDS:
    pr = runs[s][1]
    lr = stats.linregress(pr["round"], pr["worst_mae"])
    df = len(pr["round"]) - 2
    tcrit = stats.t.ppf(0.975, df)
    lo, hi = lr.slope - tcrit*lr.stderr, lr.slope + tcrit*lr.stderr
    c = lo <= 0 <= hi
    slopes.append(lr.slope); cross.append(c)
    signs.append("+" if lr.slope > 0 else "-")
    w(f"| {s} | {lr.slope:.3e} | {lr.slope*200:+.6f} | {lr.pvalue:.3g} | "
      f"[{lo:.2e}, {hi:.2e}] | {'yes' if c else 'NO (sig.)'} | {'+' if lr.slope>0 else '-'} |")
w("")
max_abs_slope200 = max(abs(sl)*200 for sl in slopes)
mixed_or_flat = (len(set(signs)) > 1) or all(cross)
w(f"Max |slope×200| = {max_abs_slope200:.6f} MAE; signs = {signs}; "
  f"all CIs cross zero = {all(cross)}.\n")

# Decision rule (C3)
cond_acc = bool((acc4 >= 0.935).all())
cond_drift = bool(max_abs_slope200 < 1e-3 and mixed_or_flat)
holds = cond_acc and cond_drift
w("## Headline decision (C3)\n")
w(f"- All three 4-bit acc ≥ 93.5%? **{cond_acc}** ({[f'{a*100:.2f}%' for a in acc4]})")
w(f"- All drift |slope×200| < 1e-3 AND (mixed signs OR all flat)? **{cond_drift}** "
  f"(max |slope×200|={max_abs_slope200:.2e}, mixed/flat={mixed_or_flat})")
w(f"\n### VERDICT: HEADLINE {'HOLDS' if holds else 'DOES NOT HOLD'}\n")
w(f"Reporting string for paper: **{acc4.mean()*100:.1f}\\% ± {acc4.std(ddof=1)*100:.1f}\\%** "
  f"4-bit accuracy across three seeds (range {acc4.min()*100:.1f}–{acc4.max()*100:.1f}%).\n")

with open(os.path.join(ROOT, "fu6b_three_seed_summary.md"), "w") as f:
    f.write("\n".join(L) + "\n")
print("\n".join(L))

# ── Figure (C5) ──────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5.5))
stacked, rounds = [], None
for s in SEEDS:
    pr = runs[s][1]
    rounds = pr["round"]
    ax.plot(pr["round"], pr["worst_mae"], lw=1.0, alpha=0.75, label=f"seed {s}")
    stacked.append(pr["worst_mae"])
stacked = np.array(stacked)
m, sd = stacked.mean(0), stacked.std(0, ddof=1)
ax.plot(rounds, m, color="black", lw=2.2, label="mean")
ax.fill_between(rounds, m - sd, m + sd, color="black", alpha=0.15, label="±1 std")
ax.set_xlabel("Update round"); ax.set_ylabel("worst-matrix MAE")
ax.set_title("FU-6B 200-round stability — multi-seed (128×128, N=4, 4-bit, 256²×32)")
ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout()
out = os.path.join(os.environ.get("FIGURES_DIR", os.path.join(ROOT, "figures")), "fig_128_multiseed_trajectory.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=300); plt.close(fig)
print("\n[plot] wrote", out)
