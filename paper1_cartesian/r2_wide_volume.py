"""
r2_wide_volume.py — Compute R^2 for the ppw power-law fit on several subsets of the
25-point scaling dataset (READ-ONLY on the source CSV), to obtain the wide-volume-only
R^2 requested in Round 6 Issue 2.

Original fit (rerun_analysis.py): log10(MAE) ~ log10(ppw) via polyfit on `main_points`
= all geometries EXCEPT the depth sweep (geometry not starting with "depth-"). That fit
gives the paper's MAE ~ ppw^-0.372 and the "R^2 = 0.27 across all geometries".

Wide-volume subset (this script, per spec): NX == NY, NX >= 256, NZ <= 64. The depth
sweep (256^2 x {8,16,64}, fixed ppw=64) confounds a ppw fit, so the canonical wide fit
also excludes it; both variants are reported.
"""
import os
import numpy as np
from scipy import stats

PAPER1_ROOT = os.environ.get("PAPER1_ROOT", os.path.dirname(os.path.abspath(__file__)))
CSV = os.environ.get("SCALING_CSV", os.path.join(PAPER1_ROOT, "results", "followup", "scaling_law_data.csv"))

rows = []
with open(CSV) as f:
    header = f.readline().strip().split(",")
    for line in f:
        parts = line.rstrip("\n").split(",")
        d = dict(zip(header, parts))
        vol = d["volume"].lower().split("x")
        nx, ny, nz = int(vol[0]), int(vol[1]), int(vol[2])
        rows.append({
            "ppw": float(d["px_per_weight"]),
            "mae": float(d["worst_mae"]),
            "geometry": d["geometry"],
            "nx": nx, "ny": ny, "nz": nz,
            "source": d["source"],
        })

def fit(subset, label):
    ppw = np.array([r["ppw"] for r in subset], float)
    mae = np.array([r["mae"] for r in subset], float)
    m = (ppw > 0) & (mae > 0)
    x, y = np.log10(ppw[m]), np.log10(mae[m])
    lr = stats.linregress(x, y)
    r2 = lr.rvalue ** 2
    print(f"\n[{label}]  n={m.sum()}")
    print(f"  slope (exponent) = {lr.slope:.3f}   intercept(log10) = {lr.intercept:.3f}")
    print(f"  R^2 = {r2:.4f}   (Pearson r = {lr.rvalue:.3f}, p = {lr.pvalue:.3g})")
    return lr.slope, r2, int(m.sum())

print("=" * 70)
print("Subset fits: log10(MAE) ~ log10(ppw)")
print("=" * 70)

# 1. All 25 points (cross-check)
fit(rows, "ALL 25 points (incl. depth sweep)")

# 2. main_points = non-depth (replicate original -0.372 / 0.27 fit)
main = [r for r in rows if not r["geometry"].startswith("depth-")]
s_main, r2_main, n_main = fit(main, "main_points = all non-depth geometries (original paper fit)")

# 3. wide by dimension, INCLUDING any depth points that qualify
wide_incl = [r for r in rows if r["nx"] == r["ny"] and r["nx"] >= 256 and r["nz"] <= 64]
fit(wide_incl, "WIDE (NX=NY>=256, NZ<=64) — incl. depth-sweep points")

# 4. wide by dimension, EXCLUDING depth sweep  <-- canonical wide-only fit
wide_nodepth = [r for r in wide_incl if not r["geometry"].startswith("depth-")]
s_w, r2_w, n_w = fit(wide_nodepth, "WIDE, excl. depth sweep  <== canonical wide-volume fit")
print("   members:", sorted(r["source"] for r in wide_nodepth))

print("\n" + "=" * 70)
print(f"HEADLINE NUMBERS FOR PAPER:")
print(f"  All-non-depth (paper's existing fit): exponent {s_main:.3f}, R^2 {r2_main:.2f}  (n={n_main})")
print(f"  Wide-volume-only (excl. depth):       exponent {s_w:.3f}, R^2 {r2_w:.2f}  (n={n_w})")
print("=" * 70)
