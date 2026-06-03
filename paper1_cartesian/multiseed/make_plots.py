"""
make_plots.py — Figures for the multi-seed replication. Robust to partial data.

  1) fu6a_multiseed_trajectory.png — worst_mae vs round, all seeds overlaid,
     plus across-seed mean +/- std envelope. 300 DPI.
  2) n_scaling_multiseed_comparison.png — grouped bars of worst_mae and mean_mae
     for N=2 vs N=4 with across-seed std error bars. 300 DPI.
"""
import os
import glob
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("MULTISEED_ROOT", os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)


def fu6a_trajectory():
    dirs = sorted(glob.glob(os.path.join(ROOT, "fu6a_seed_*")),
                  key=lambda d: int(d.split("_")[-1]))
    series = []
    for d in dirs:
        p = os.path.join(d, "per_round.csv")
        if os.path.exists(p) and os.path.exists(os.path.join(d, "config.json")):
            pr = np.genfromtxt(p, delimiter=",", names=True)
            series.append((int(d.split("_")[-1]), pr["round"], pr["worst_mae"]))
    if not series:
        print("[plot] no FU-6A runs yet"); return
    fig, ax = plt.subplots(figsize=(9, 5.5))
    minlen = min(len(s[2]) for s in series)
    stacked = np.array([s[2][:minlen] for s in series])
    rounds = series[0][1][:minlen]
    for seed, r, y in series:
        ax.plot(r, y, lw=1.0, alpha=0.7, label=f"seed {seed}")
    if len(series) > 1:
        m = stacked.mean(0); sd = stacked.std(0, ddof=1)
        ax.plot(rounds, m, color="black", lw=2.2, label="mean")
        ax.fill_between(rounds, m - sd, m + sd, color="black", alpha=0.15,
                        label="±1 std")
    ax.set_xlabel("Update round"); ax.set_ylabel("worst-matrix MAE")
    ax.set_title("FU-6A 200-round stability — multi-seed (32×32, N=4, 256²×32)")
    ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIG, "fu6a_multiseed_trajectory.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print("[plot] wrote", out, f"({len(series)} seeds)")


def nscaling_bars():
    def collect(N):
        out = {}
        for d in sorted(glob.glob(os.path.join(ROOT, f"wv_n{N}_seed_*"))):
            cj = os.path.join(d, "config.json")
            if os.path.exists(cj):
                out[int(d.split("_")[-1])] = json.load(open(cj))
        return out
    n2, n4 = collect(2), collect(4)
    if not n2 or not n4:
        print("[plot] N-scaling incomplete"); return

    def agg(dct, key):
        v = np.array([c[key] for c in dct.values()])
        return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)

    metrics = ["worst_mae", "mean_mae"]
    keys = {"worst_mae": "final_worst_mae", "mean_mae": "final_mean_mae"}
    n2_means = [agg(n2, keys[m])[0] for m in metrics]
    n2_errs = [agg(n2, keys[m])[1] for m in metrics]
    n4_means = [agg(n4, keys[m])[0] for m in metrics]
    n4_errs = [agg(n4, keys[m])[1] for m in metrics]

    x = np.arange(len(metrics)); width = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    b1 = ax.bar(x - width/2, n2_means, width, yerr=n2_errs, capsize=5,
                label=f"N=2 (seeds {sorted(n2)})", color="#4C72B0")
    b2 = ax.bar(x + width/2, n4_means, width, yerr=n4_errs, capsize=5,
                label=f"N=4 (seeds {sorted(n4)})", color="#C44E52")
    ax.set_xticks(x); ax.set_xticklabels(["worst MAE", "mean MAE"])
    ax.set_ylabel("MAE at round 50")
    ax.set_title("N-scaling regularisation — N=2 vs N=4 (32×32, 256²×32, 50 rounds)")
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.4f}",
                        (bar.get_x() + bar.get_width()/2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = os.path.join(FIG, "n_scaling_multiseed_comparison.png")
    fig.savefig(out, dpi=300); plt.close(fig)
    print("[plot] wrote", out)


if __name__ == "__main__":
    fu6a_trajectory()
    nscaling_bars()
