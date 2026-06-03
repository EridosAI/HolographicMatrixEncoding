"""
fu6b_reproduce_check.py — Fast faithfulness gate (Step A3) before the ~5h/seed runs.
Runs FU-6B at seed=42 for a few rounds and compares the early worst_mae and 4-bit
accuracy trajectories against the committed FU-6B checkpoint. The update schedule is
generated sequentially from the same RNG, so round t matches regardless of total rounds.
"""
import os
import numpy as np
import torch
from fu6b_core import run_fu6b_experiment, CML_DIR

N_CHECK = 3
out_dir = os.path.join(os.environ.get("MULTISEED_ROOT", os.path.dirname(os.path.abspath(__file__))), "_reprocheck_fu6b_seed42")

s = run_fu6b_experiment(seed=42, num_rounds=N_CHECK, max_iter=350,
                        out_dir=out_dir, rows=128, N=4, nx=256, ny=256, nz=32, k=5, log_every=1)

ck = torch.load(os.path.join(CML_DIR, "results/followup/checkpoints/FU-6B_checkpoint.pt"),
                map_location="cpu", weights_only=False)
ex_worst = np.array(ck["cum_mae_history"], dtype=np.float64).max(axis=0)[:N_CHECK]
ex_4bit = np.array(ck["acc_4bit_history"], dtype=np.float64)[:N_CHECK] if ck.get("acc_4bit_history") else None

new = torch.load(os.path.join(out_dir, "checkpoint.pt"), map_location="cpu", weights_only=False)
fr_worst = np.array(new["worst_traj"], dtype=np.float64)[:N_CHECK]
fr_4bit = np.array(new["acc_4bit_history"], dtype=np.float64)[:N_CHECK]

dw = np.abs(fr_worst - ex_worst)
print("\n=== FU-6B seed=42 reproduce check (rounds 0..%d) ===" % (N_CHECK - 1))
print("round | existing worst | fresh worst | absdiff | existing 4bit | fresh 4bit")
for t in range(N_CHECK):
    e4 = ex_4bit[t] if ex_4bit is not None else float("nan")
    print(f"  {t}   | {ex_worst[t]:.6f} | {fr_worst[t]:.6f} | {dw[t]:.2e} | "
          f"{e4:.4f} | {fr_4bit[t]:.4f}")
print(f"worst_mae: mean absdiff={dw.mean():.3e}  max absdiff={dw.max():.3e}")
verdict = "PASS (bit-identical / within GPU floor)" if dw.max() < 5e-3 else \
          "FAIL (diverges beyond floor — STOP per spec A3)"
print("VERDICT:", verdict)
