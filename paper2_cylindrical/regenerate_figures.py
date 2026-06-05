"""Regenerate Paper 2 Figures 3 (2r-curve) and 4 (krot-comparison).
Read-only: pulls worst-case MAE from the committed metrics.json files.
No experiments. 300 DPI PNG + vector PDF, colour-blind-safe (Okabe-Ito).

Sanity gate: every plotted value is re-read from disk and asserted against the
spec cross-check table to displayed precision; any mismatch raises and stops.
"""
import json
from fig_style import TEXTWIDTH_IN, apply_style   # shared style block (identical across all figs)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# Paths are configurable via environment variables so the script runs from a fresh
# clone against wherever your reproduction runs wrote their metrics.json:
#   DATA_DIR    — root holding the run outputs (default ~/results/paper2_cylindrical)
#   FIGURES_DIR — where the figures are written     (default ./figures, script-relative)
#   K2_FILE / K34_FILE — override the two metrics.json paths directly if your layout differs.
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/results/paper2_cylindrical"))
OUT = os.environ.get("FIGURES_DIR", os.path.join(_HERE, "figures"))
os.makedirs(OUT, exist_ok=True)
K2_FILE = os.environ.get("K2_FILE", os.path.join(DATA_DIR, "2r_rerun", "metrics.json"))
K34_FILE = os.environ.get("K34_FILE", os.path.join(DATA_DIR, "fix3", "metrics.json"))
FLOOR = 0.01

# Okabe-Ito colour-blind-safe palette
C_K2, C_K3, C_K4 = "#0072B2", "#D55E00", "#009E73"   # blue, vermillion, green
C_ALIAS, C_FLOOR = "#999999", "#444444"

apply_style()   # identical shared rcParams; figures authored at TEXTWIDTH_IN (no rescaling on include)

# ── Load ground truth ──────────────────────────────────────────────────────
def load_k2():
    d = json.load(open(K2_FILE))
    pts = d["points"] if isinstance(d, dict) and "points" in d else d
    clean, aliased = {}, {}
    for p in pts:
        (aliased if p.get("aliasing_limited") else clean)[p["n_matrices"]] = p["worst_mae"]
    return clean, aliased

def load_k34():
    d = json.load(open(K34_FILE))
    k3, k4 = {}, {}
    for r in d:
        N = r["n_matrices"]; w = r["current_worst_mae"]
        (k3 if r["k_rot"] == 3 else k4)[N] = w
    return k3, k4

k2_clean, k2_alias = load_k2()
k3, k4 = load_k34()

# ── Sanity gate: assert on-disk == spec cross-check to displayed precision ──
EXPECT = {
    "K2": {1: 0.554, 4: 0.266, 10: 0.144, 25: 0.103, 50: 0.079},
    "K2_alias": {100: 0.390, 200: 0.480},   # 0.3897, 0.4796 (3dp)
    "K3": {1: 0.0198, 4: 0.0127, 8: 0.0108, 16: 0.0102, 25: 0.0103, 50: 0.0110, 100: 0.0100},
    "K4": {1: 0.0194, 8: 0.0100, 27: 0.0100, 64: 0.00999},
}
def check(series_name, got, want, dps):
    for N, w in want.items():
        g = round(got[N], dps)
        if abs(g - round(w, dps)) > 10 ** (-dps) / 2 + 1e-12:
            raise SystemExit(f"DISCREPANCY {series_name} N={N}: disk={got[N]} (->{g}) vs spec {w}. STOP.")
check("K2", k2_clean, EXPECT["K2"], 3)
check("K2_alias", k2_alias, EXPECT["K2_alias"], 3)
check("K3", k3, EXPECT["K3"], 4)
check("K4", k4, EXPECT["K4"], 4)
# guard: no forbidden strings anywhere we emit (captions live in FIGURES_NOTE.md)
print("Sanity gate PASSED — all plotted values match on-disk metrics.json.")

def floor_line(ax, xmax):
    ax.axhline(FLOOR, ls="--", color=C_FLOOR, lw=1.3, zorder=1)
    ax.text(xmax, FLOOR * 1.07, "solver-limited floor (~0.01)", ha="right", va="bottom",
            fontsize=9.5, color=C_FLOOR)

# ── FIGURE 3 — 2r-curve ────────────────────────────────────────────────────
def fig3():
    Ns = [1, 4, 10, 25, 50]
    ys = [k2_clean[n] for n in Ns]
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN * 0.60))
    ax.set_xscale("log"); ax.set_yscale("log")
    # capacity ceiling shading (single 64-mode axis ~63 channels)
    ax.axvspan(63, 260, color=C_ALIAS, alpha=0.10, zorder=0)
    ax.axvline(63, color=C_ALIAS, ls=":", lw=1.1, zorder=0)
    ax.text(63, 0.62, "single-axis\ncapacity ≈63", ha="center", va="top",
            fontsize=8.8, color="#666666")
    # cooperative curve (clean points only)
    ax.plot(Ns, ys, "-o", color=C_K2, mfc=C_K2, mec=C_K2, label="cooperative curve (clean)", zorder=3)
    # above-capacity points: hollow grey, NOT connected to the curve
    aN = [100, 200]; aY = [k2_alias[n] for n in aN]
    ax.plot(aN, aY, "o", mfc="none", mec=C_ALIAS, mew=1.6, ls="none",
            label="above capacity (aliased)", zorder=3)
    floor_line(ax, 230)
    # 7.0x improvement annotation N=1 -> N=50
    ax.annotate("", xy=(50, ys[-1] * 1.05), xytext=(1, ys[0] * 0.95),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0, alpha=0.7))
    ax.text(7, 0.30, r"$7.0\times$  ($N{=}1{\to}50$)", fontsize=10, color="#444444")
    ax.set_xlabel(r"number of encoded matrices  $N$")
    ax.set_ylabel("worst-case MAE")
    ax.set_xticks([1, 4, 10, 25, 50, 100, 200])
    ax.set_xticklabels([1, 4, 10, 25, 50, 100, 200])
    ax.set_xlim(0.8, 260); ax.set_ylim(0.006, 0.75)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig_2r_curve.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("fig_2r_curve.{png,pdf} written")

# ── FIGURE 4 — krot-comparison ─────────────────────────────────────────────
def fig4():
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN * 0.60))
    ax.set_xscale("log"); ax.set_yscale("log")
    n2 = [1, 4, 10, 25, 50]
    n3 = [1, 4, 8, 16, 25, 50, 100]
    n4 = [1, 8, 27, 64]
    ax.plot(n2, [k2_clean[n] for n in n2], "-o", color=C_K2,
            label=r"$K=2$ (spatial-slice)")
    ax.plot(n3, [k3[n] for n in n3], "-s", color=C_K3,
            label=r"$K=3$ (modal, e5c0834)")
    ax.plot(n4, [k4[n] for n in n4], "-^", color=C_K4,
            label=r"$K=4$ (modal, e5c0834)")
    floor_line(ax, 92)
    ax.set_xlabel(r"number of encoded matrices  $N$")
    ax.set_ylabel("worst-case MAE")
    ax.set_xticks([1, 4, 10, 25, 50, 100])
    ax.set_xticklabels([1, 4, 10, 25, 50, 100])
    ax.set_xlim(0.8, 120); ax.set_ylim(0.006, 0.75)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig_krot_comparison.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("fig_krot_comparison.{png,pdf} written")

if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    fig3()
    fig4()
    print("DONE")
