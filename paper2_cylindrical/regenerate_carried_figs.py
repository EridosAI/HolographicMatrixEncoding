"""Regenerate Paper 2 Figs 2 (advantage), 6 (M1 helper ablation), 7 (M2 random-vs-orthogonal)
from their committed data, using the shared style and the document text width. The original
ad-hoc scripts were not on disk; this reproduces the same content (no data changed), restyled.
Internal titles ("M1v2", "M2ext", "DN_MAX") removed/rewritten per spec.
"""
import os
import json
import numpy as np
from fig_style import TEXTWIDTH_IN, apply_style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

apply_style()
# Configurable via env vars (see regenerate_figures.py). RES is the results root that
# holds the L2-A/L2-B (paper2_functional) and mechanism (paper2_mechanism*) sub-dirs.
# NOTE: the upstream experiments that PRODUCE paper2_functional/{L2A,L2B}_results.json
# (the Fig-2 advantage data) are not part of this release — this script only re-plots
# committed results. See README "Reproduction" / PAPER2_REPO_NOTES.md.
_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("FIGURES_DIR", os.path.join(_HERE, "figures"))
os.makedirs(OUT, exist_ok=True)
RES = os.environ.get("RESULTS_ROOT", os.path.expanduser("~/results/paper2_cylindrical"))
# Okabe-Ito
BLUE, VERM, ORANGE, GREEN, PURPLE = "#0072B2", "#D55E00", "#E69F00", "#009E73", "#CC79A7"


def seed_mean_std(d):  # d = {seed: {...}} -> (mean, std) of mat1_mae over seeds
    v = [x["mat1_mae"] for x in d.values()]
    return float(np.mean(v)), float(np.std(v))


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"{name}.{{png,pdf}} written")


# ───────────────────── FIGURE 2 — advantage (2-panel) ─────────────────────
def fig_advantage():
    L2A = json.load(open(f"{RES}/paper2_functional/L2A_results.json"))
    L2B = json.load(open(f"{RES}/paper2_functional/L2B_results.json"))
    Na = sorted((int(k) for k in L2A), key=int)
    holo = [L2A[str(n)]["matrix1_mae"] for n in Na]
    def base(key):
        b = L2B[key]; ns = sorted((int(k) for k in b), key=int)
        return ns, [b[str(n)]["matrix1_mae"] for n in ns]
    ns_sup, sup = base("superposition")
    ns_rp, rp = base("random_projection")
    ns_bm, bm = base("binary_masking")
    # sanity gate (research-log values; data must not shift)
    assert abs(holo[-1] - 0.0312) < 0.002, holo[-1]
    assert abs(sup[-1] - 0.5015) < 0.01 and abs(rp[-1] - 0.5015) < 0.01, (sup[-1], rp[-1])
    assert max(bm) < 1e-6, max(bm)

    # Two-panel: full text width so fonts render true, but taller than the single-panel
    # figs so each panel keeps a legible plot area (the 0.42 height of the font pass
    # squashed the plots). Local one-point-smaller tick/label fonts for this 2-panel fig
    # only (the shared block stays 11/9 for the single-panel figures). The rc_context
    # wraps plotting AND save so tick-label sizes resolve at draw time.
    with plt.rc_context({"axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.titlesize": 10, "legend.fontsize": 8}):
        fig, (axA, axB) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN * 0.50))
        # (a) first-matrix fidelity vs density
        axA.plot(Na, holo, "-o", color=BLUE, label="Holographic (cooperative)")
        axA.plot(ns_sup, sup, "-s", color=VERM, label="Superposition")
        axA.plot(ns_rp, rp, "-^", color=ORANGE, label="Random projection")
        axA.plot(ns_bm, bm, "-D", color=PURPLE, ms=4, label="Binary masking")
        axA.set_xlabel(r"number of matrices  $N$"); axA.set_ylabel("matrix-1 MAE")
        axA.set_title("First-matrix fidelity vs density")
        axA.legend(loc="center right", framealpha=0.95)
        axA.set_ylim(-0.02, 0.55)
        # (b) holographic encoding quality vs N
        axB.plot(Na, [L2A[str(n)]["worst_mae"] for n in Na], "-o", color=VERM, label="worst MAE")
        axB.plot(Na, [L2A[str(n)]["mean_mae"] for n in Na], "-s", color=GREEN, label="mean MAE")
        axB.plot(Na, [L2A[str(n)]["matrix1_mae"] for n in Na], "-^", color=BLUE, label="matrix-1 MAE")
        axB.set_xlabel(r"number of matrices  $N$"); axB.set_ylabel("MAE")
        axB.set_title("Holographic encoding quality vs $N$")
        axB.legend(loc="upper right", framealpha=0.95)
        save(fig, "fig_advantage")


# ───────────────────── FIGURE 6 — M1 helper ablation (bars) ─────────────────────
def fig_m1_ablation():
    d = f"{RES}/paper2_mechanism_v2/M1v2"
    A = json.load(open(f"{d}/phase_A.json"))
    B = json.load(open(f"{d}/phase_B.json"))
    C = json.load(open(f"{d}/phase_C.json"))
    D = json.load(open(f"{d}/phase_D.json"))
    bars = []  # (label, mean, std, colour)
    m, s = seed_mean_std(A); bars.append(("A: solo (N=1)", m, s, BLUE))
    for N in (4, 10, 25, 50):
        m, s = seed_mean_std(B[str(N)]); bars.append((f"B: joint (N={N})", m, s, GREEN))
    # Only C2 is a Table 5 / §6.1 condition; C1 (freeze read-only) and C3 (fresh solo)
    # are not in the table or protocol and are excluded from the plot (source data kept).
    for ck, lab in (("C2", "C2: remove helpers"),):
        m, s = seed_mean_std(C[ck]); bars.append((lab, m, s, ORANGE))
    dv = [x["mat1_mae_after"] for x in D.values()]
    bars.append(("D: add helpers", float(np.mean(dv)), float(np.std(dv)), PURPLE))
    # sanity gate vs Table 5 (7 bars: A, B-4, B-10, B-25, B-50, C2, D)
    assert len(bars) == 7, f"expected 7 bars, got {len(bars)}"
    assert abs(bars[0][1] - 0.032) < 0.002 and abs(bars[4][1] - 0.015) < 0.002, bars
    assert abs(bars[5][1] - 0.018) < 0.002 and abs(bars[6][1] - 0.021) < 0.002, bars

    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN * 0.46))
    x = np.arange(len(bars))
    ax.bar(x, [b[1] for b in bars], yerr=[b[2] for b in bars], color=[b[3] for b in bars],
           capsize=3, error_kw=dict(lw=1.0), zorder=3, width=0.72)
    for xi, b in zip(x, bars):
        ax.text(xi, b[1] + b[2] + 0.001, f"{b[1]:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("matrix-1 MAE")
    ax.set_ylim(0, 0.046); ax.grid(axis="x", alpha=0)
    save(fig, "fig_m1_ablation")


# ───────────────────── FIGURE 7 — M2 random vs orthogonal ─────────────────────
def fig_ortho_advantage():
    def load(path):  # each series over its own committed N range
        g = json.load(open(path)); ns = sorted((int(k) for k in g), key=int)
        m = np.array([seed_mean_std(g[str(n)])[0] for n in ns])
        s = np.array([seed_mean_std(g[str(n)])[1] for n in ns])
        return ns, m, s
    n_r1, r1, r1s = load(f"{RES}/paper2_mechanism_v2/M2ext/group_random.json")      # Δn=0.1
    n_o1, o1, o1s = load(f"{RES}/paper2_mechanism_v2/M2ext/group_orthogonal.json")
    n_r5, r5, r5s = load(f"{RES}/paper2_mechanism/M2/group_random.json")            # Δn=0.005
    n_o5, o5, o5s = load(f"{RES}/paper2_mechanism/M2/group_orthogonal.json")        # only N<=10
    # sanity gate vs Table 6 (Δn=0.1, N=25 is index 3 of [1,4,10,25,50])
    assert abs(r1[3] - 0.029) < 0.002 and abs(o1[3] - 0.005) < 0.002, (r1[3], o1[3])

    # Pre-Okabe-Ito orange/blue scheme with shaded bands (reverted per spec): Random=blue,
    # Orthogonal=orange. Markers distinguish series independent of colour (Random=circle,
    # Ortho=square); linestyle distinguishes density (Δn=0.1 solid, Δn=0.005 dashed).
    BLUE7, ORANGE7 = "#1f77b4", "#ff7f0e"
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN * 0.60))
    def band(ns, m, s, col, ls, mk):
        ax.plot(ns, m, color=col, ls=ls, marker=mk)
        ax.fill_between(ns, m - s, m + s, color=col, alpha=0.15)
    band(n_r1, r1, r1s, BLUE7,   "-",  "o")   # Random, Δn=0.1
    band(n_o1, o1, o1s, ORANGE7, "-",  "s")   # Orthogonal, Δn=0.1
    band(n_r5, r5, r5s, BLUE7,   "--", "o")   # Random, Δn=0.005
    band(n_o5, o5, o5s, ORANGE7, "--", "s")   # Orthogonal, Δn=0.005 (N<=10)
    ax.set_xlabel(r"number of matrices  $N$"); ax.set_ylabel("matrix-1 MAE")
    ax.set_xticks([1, 4, 10, 25, 50]); ax.set_xticklabels([1, 4, 10, 25, 50])
    # Explicit legend handles so each entry carries its real linestyle AND marker;
    # handlelength long enough that the solid/dashed distinction is visible.
    handles = [
        Line2D([0], [0], color=BLUE7,   ls="-",  marker="o", label=r"Random, $\Delta n_{\max}{=}0.1$"),
        Line2D([0], [0], color=ORANGE7, ls="-",  marker="s", label=r"Orthogonal, $\Delta n_{\max}{=}0.1$"),
        Line2D([0], [0], color=BLUE7,   ls="--", marker="o", label=r"Random, $\Delta n_{\max}{=}0.005$"),
        Line2D([0], [0], color=ORANGE7, ls="--", marker="s", label=r"Orthogonal, $\Delta n_{\max}{=}0.005$ ($N\leq10$)"),
    ]
    ax.legend(handles=handles, loc="upper left", framealpha=0.95, ncol=1, handlelength=3.0)
    save(fig, "fig_ortho_advantage")


if __name__ == "__main__":
    fig_advantage()
    fig_m1_ablation()
    fig_ortho_advantage()
    print("CARRIED FIGS DONE — sanity gates passed (data matches Tables 5/6 & research log).")
