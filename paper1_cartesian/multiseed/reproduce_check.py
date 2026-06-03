"""
reproduce_check.py — Fast faithfulness check before committing to the full runs.

Runs the FU-6A config at seed=42 for only the first few rounds, then compares
the early worst_mae trajectory against the committed FU-6A checkpoint's first
rounds. Because the update schedule is generated sequentially from the same
RNG (seed+1000), round t's perturbations are identical regardless of total
round count, so a 5-round run reproduces rounds 0-4 of the 200-round run up to
GPU (cudnn) nondeterminism.
"""
import os
import sys
import numpy as np
import torch
from replication_core import run_continual_experiment, CML_DIR

N_CHECK = 5
out_dir = os.path.join(os.environ.get("MULTISEED_ROOT", os.path.dirname(os.path.abspath(__file__))), "_reprocheck_fu6a_seed42")

s = run_continual_experiment(
    N=4, num_rounds=N_CHECK, max_iter=100, seed=42,
    out_dir=out_dir, exp_label="FU-6A-reprocheck", rows=32,
    nx=256, ny=256, nz=32, k=5, log_every=1)

ck = torch.load(os.path.join(CML_DIR, "results/followup/checkpoints/FU-6A_checkpoint.pt"),
                map_location="cpu", weights_only=False)
existing = np.array(ck["cum_mae_history"], dtype=np.float64).max(axis=0)[:N_CHECK]

new_ck = torch.load(os.path.join(out_dir, "checkpoint.pt"),
                    map_location="cpu", weights_only=False)
fresh = np.array(new_ck["worst_traj"], dtype=np.float64)[:N_CHECK]

diff = np.abs(fresh - existing)
print("\n=== FU-6A seed=42 reproduce check (rounds 0..%d) ===" % (N_CHECK - 1))
print("round | existing worst_mae | fresh worst_mae | abs diff")
for t in range(N_CHECK):
    print(f"  {t}   |   {existing[t]:.6f}      |   {fresh[t]:.6f}    | {diff[t]:.2e}")
print(f"mean abs diff = {diff.mean():.3e}   max abs diff = {diff.max():.3e}")
# Heuristic: faithful if within a few e-3 (GPU nondeterminism), not e-1 (logic bug).
verdict = "PASS (within GPU-nondeterminism band)" if diff.max() < 5e-3 else \
          "REVIEW (diff larger than expected nondeterminism)"
print("VERDICT:", verdict)
