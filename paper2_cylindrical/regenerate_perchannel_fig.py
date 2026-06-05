"""Paper 2 — per-channel MAE distribution figure (fig:per-channel).
Plotting only; reads saved per-channel arrays from disk. Sibling to regenerate_figures.py.

Sanity gate: re-reads every value from the on-disk JSON and asserts the derived stats
match the manuscript (K4-N64 / K3-N100 median 0.0081, max 0.0100, max/median ~1.2,
0 channels above 2x median). STOP on mismatch — JSON is ground truth.
"""
import os, json, math
from fig_style import TEXTWIDTH_IN, apply_style   # shared style block (identical across all figs)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Configurable via env vars (see regenerate_figures.py). The per-channel arrays come from
# the run outputs: K3/K4 from the fix3 run dirs (per_channel_uniformity.json, key
# `per_channel_mae`), K2 from the 2R sweep (metrics.json, key `per_mode_mae`).
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/results/paper2_cylindrical"))
OUT = os.environ.get("FIGURES_DIR", os.path.join(_HERE, "figures"))
os.makedirs(OUT, exist_ok=True)
K4 = os.environ.get("K4_FILE", os.path.join(DATA_DIR, "fix3", "runs", "4R-N64", "per_channel_uniformity.json"))
K3 = os.environ.get("K3_FILE", os.path.join(DATA_DIR, "fix3", "runs", "3R-N100", "per_channel_uniformity.json"))
K2 = os.environ.get("K2_FILE", os.path.join(DATA_DIR, "2r_rerun", "sweep", "F1-2R", "2R-N100", "metrics.json"))

C_WITHIN, C_ABOVE = "#0072B2", "#D55E00"   # Okabe-Ito blue / vermillion
C_MED, C_2X = "#444444", "#999999"

apply_style()   # identical shared rcParams; figure authored at TEXTWIDTH_IN


def med(a): return sorted(a)[len(a) // 2] if len(a) % 2 else 0.5 * (sorted(a)[len(a)//2-1] + sorted(a)[len(a)//2])

# ---- load (real per-channel arrays, all three) ----
k4 = json.load(open(K4))["per_channel_mae"]
k3 = json.load(open(K3))["per_channel_mae"]
k2 = json.load(open(K2))["per_mode_mae"]
assert len(k4) == 64 and len(k3) == 100 and len(k2) == 100, (len(k4), len(k3), len(k2))

# ---- sanity gate vs manuscript ----
def stats(a):
    m = med(a); mx = max(a)
    return m, mx, mx / m, sum(1 for x in a if x > 2 * m)
for name, a, exp in [("K4-N64", k4, (0.0081, 0.0100, 1.23)), ("K3-N100", k3, (0.0081, 0.0100, 1.22))]:
    m, mx, ratio, n_above = stats(a)
    assert abs(round(m, 4) - exp[0]) <= 0.0001, f"{name} median {m} != {exp[0]}"
    assert abs(round(mx, 4) - exp[1]) <= 0.0001, f"{name} max {mx} != {exp[1]}"
    assert abs(round(ratio, 2) - exp[2]) <= 0.01, f"{name} max/median {ratio} != {exp[2]}"
    assert n_above == 0, f"{name} has {n_above} channels above 2x median"
# K2 bimodal split check (28 clean ~0.041 + 72 aliased ~0.255)
k2_clean = [x for x in k2 if x < 0.1]; k2_alias = [x for x in k2 if x >= 0.1]
assert len(k2_clean) == 28 and len(k2_alias) == 72, (len(k2_clean), len(k2_alias))
print(f"Sanity gate PASSED. K4-N64 {stats(k4)}; K3-N100 {stats(k3)}; "
      f"K2-N100 split {len(k2_clean)}@{sum(k2_clean)/28:.3f} + {len(k2_alias)}@{sum(k2_alias)/72:.3f}")

# ---- plot: three horizontal strip rows, shared log-x ----
rows = [
    # (title, caption, data, colour, show_median_markers)
    ("$K=4$, $N=64$", "within capacity", k4, C_WITHIN, True),
    ("$K=3$, $N=100$", "within capacity", k3, C_WITHIN, True),
    ("$K=2$, $N=100$", "above capacity (aliased)", k2, C_ABOVE, False),
]
fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN * 0.52))
# deterministic jitter (no RNG): spread points evenly in a band
def jitter(n, y0, h=0.30):
    if n == 1: return [y0]
    return [y0 - h + 2 * h * (i / (n - 1)) for i in range(n)]

for yi, (title, cap, arr, col, show_med) in enumerate(rows):
    y0 = len(rows) - 1 - yi
    ys = jitter(len(arr), y0)
    ax.scatter(arr, ys, s=14, color=col, alpha=0.65, edgecolors="none", zorder=3)
    if show_med:  # median / 2x-median are the uniformity proof for within-capacity rows only
        m = med(arr)
        ax.plot([m, m], [y0 - 0.34, y0 + 0.34], color=C_MED, lw=1.6, zorder=4)
        ax.plot([2 * m, 2 * m], [y0 - 0.34, y0 + 0.34], color=C_2X, lw=1.3, ls="--", zorder=4)
    ax.text(0.0028, y0 + 0.28, title, va="center", ha="left", fontsize=11)
    ax.text(0.0028, y0 - 0.30, cap, va="center", ha="left", fontsize=8.5, color=col, style="italic")

ax.set_xscale("log")
ax.set_xlim(0.0026, 0.6)
ax.set_ylim(-0.6, len(rows) - 0.2)
ax.set_yticks([])
ax.set_xlabel("per-channel MAE")
ax.grid(axis="x", alpha=0.3, lw=0.6)
ax.legend(handles=[
    Line2D([0], [0], color=C_MED, lw=1.6, label="median"),
    Line2D([0], [0], color=C_2X, lw=1.3, ls="--", label="$2\\times$ median"),
], loc="upper right", frameon=True, framealpha=0.95)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/fig_per_channel.{ext}", bbox_inches="tight")
plt.close(fig)
print("fig_per_channel.{png,pdf} written to", OUT)
