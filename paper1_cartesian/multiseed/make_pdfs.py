"""
make_pdfs.py — Re-render the two multi-seed trajectory figures as vector PDF,
using the exact same source data and plotting code that produced the committed PNGs
(make_plots.py::fu6a_trajectory and fu6b_analyze.py). Vector output = high quality,
paper-ready; content (lines, mean/std band, axes, title, legend, text) is identical.
"""
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("MULTISEED_ROOT", os.path.dirname(os.path.abspath(__file__)))
OUT_DIRS = [os.path.join(ROOT, "figures")]
_extra = os.environ.get("FIGURES_DIR")
if _extra:
    OUT_DIRS.append(_extra)
for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)


def save_both(fig, basename):
    for d in OUT_DIRS:
        fig.savefig(os.path.join(d, basename + ".pdf"))  # vector PDF
    plt.close(fig)


# ── FU-6A (32×32) — verbatim from make_plots.py::fu6a_trajectory ──────────────
def fu6a():
    dirs = sorted(glob.glob(os.path.join(ROOT, "fu6a_seed_*")),
                  key=lambda d: int(d.split("_")[-1]))
    series = []
    for d in dirs:
        p = os.path.join(d, "per_round.csv")
        if os.path.exists(p) and os.path.exists(os.path.join(d, "config.json")):
            pr = np.genfromtxt(p, delimiter=",", names=True)
            series.append((int(d.split("_")[-1]), pr["round"], pr["worst_mae"]))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    minlen = min(len(s[2]) for s in series)
    stacked = np.array([s[2][:minlen] for s in series])
    rounds = series[0][1][:minlen]
    for seed, r, y in series:
        ax.plot(r, y, lw=1.0, alpha=0.7, label=f"seed {seed}")
    if len(series) > 1:
        m = stacked.mean(0); sd = stacked.std(0, ddof=1)
        ax.plot(rounds, m, color="black", lw=2.2, label="mean")
        ax.fill_between(rounds, m - sd, m + sd, color="black", alpha=0.15, label="±1 std")
    ax.set_xlabel("Update round"); ax.set_ylabel("worst-matrix MAE")
    ax.set_title("FU-6A 200-round stability — multi-seed (32×32, N=4, 256²×32)")
    ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    save_both(fig, "fig_multiseed_trajectory")
    print(f"[pdf] fig_multiseed_trajectory.pdf ({len(series)} seeds)")


# ── FU-6B (128×128 4-bit) — verbatim from fu6b_analyze.py figure block ────────
def fu6b():
    SEEDS = [42, 43, 44]
    runs = {}
    for s in SEEDS:
        pr = np.genfromtxt(os.path.join(ROOT, f"fu6b_seed_{s}", "per_round.csv"),
                           delimiter=",", names=True)
        runs[s] = pr
    fig, ax = plt.subplots(figsize=(9, 5.5))
    stacked, rounds = [], None
    for s in SEEDS:
        pr = runs[s]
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
    save_both(fig, "fig_128_multiseed_trajectory")
    print(f"[pdf] fig_128_multiseed_trajectory.pdf (3 seeds)")


if __name__ == "__main__":
    fu6a()
    fu6b()
