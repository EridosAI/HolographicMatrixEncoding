"""
replication_core.py — Faithful, seed-parameterised reimplementation of the
continual-update experiment used by FU-6A (run_followup.py::run_group6) and the
wide-volume N-scaling runs WV-4A/WV-4B (run_wide_volume.py::run_group4).

WHY a reimplementation rather than calling the original functions directly:
  - run_group6 runs BOTH FU-6A *and* the 5-hour FU-6B (128x128 4-bit) in one
    loop; run_group4 runs N=2..12. We only want one (N, rounds) cell per call.
  - The seed is a hardcoded `seed = 42` literal inside each original function.
  This module isolates exactly the FU-6A / WV-4 code path and exposes `seed`.

FAITHFULNESS (verified against the originals):
  - Both originals do, in order, for the continuous-target path:
        torch.manual_seed(seed)
        W_inits = [torch.rand(rows, cols) * 2 - 1 for _ in range(N)]
        volume  = create_volume(nx, ny, nz)          # no RNG
        biases/scales = create_readout_params() * N   # no RNG
        encode_matrices_jointly(... max_iter=750 ...) # no RNG
        torch.manual_seed(seed + 1000)
        rounds_data: per round, per matrix:
            perm     = torch.randperm(len(all_positions))[:k]
            new_vals = torch.rand(k) * 2 - 1
  - run_group6 additionally calls `np.random.default_rng(seed)` but never uses
    it on the continuous path, and creating a numpy Generator does not touch
    torch's global RNG, so omitting it leaves all torch draws identical.
  - CUDA determinism flags are deliberately NOT set (per spec): cudnn
    nondeterminism is the realistic-variance regime we are characterising.

Reference configs:
  FU-6A : N=4, num_rounds=200, max_iter=100, 32x32 in 256x256x32, continuous
  WV-4A : N=2, num_rounds=50 , max_iter=100, 32x32 in 256x256x32, continuous
  WV-4B : N=4, num_rounds=50 , max_iter=100, 32x32 in 256x256x32, continuous
"""

import os
import sys
import csv
import json
import time
import math
from datetime import datetime

import numpy as np
import torch

# ── Locate the original codebase and import its primitives ───────────────────
CML_DIR = os.environ.get(
    "PAPER1_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
if CML_DIR not in sys.path:
    sys.path.insert(0, CML_DIR)

from config import DEVICE, DTYPE_REAL  # noqa: E402
from experiment_phase4 import (  # noqa: E402
    compute_angles, create_volume, create_readout_params,
    readout_at_angle, encode_matrices_jointly, multi_targeted_update,
    DEFAULT_DN_MAX, DEFAULT_SPACING_DEG,
    DEFAULT_ENCODE_LR, DEFAULT_ENCODE_PATIENCE, DEFAULT_ENCODE_CONVERGENCE_MAE,
)


def _bucket_accuracy_ternary(W_readout, W_intended):
    """Copy of run_followup.py::bucket_accuracy_ternary (classify into {-1,0,1})."""
    W_r = W_readout.detach().cpu().numpy().astype(np.float64)
    W_i = W_intended.detach().cpu().numpy().astype(np.float64)
    cls_r = np.where(W_r > 0.5, 1.0, np.where(W_r < -0.5, -1.0, 0.0))
    cls_i = np.where(W_i > 0.5, 1.0, np.where(W_i < -0.5, -1.0, 0.0))
    return float((cls_r == cls_i).mean())


def _vram_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def run_continual_experiment(*, N, num_rounds, max_iter, seed, out_dir, exp_label,
                             rows=32, nx=256, ny=256, nz=32, k=5,
                             encode_max_iter=750, log_every=10):
    """Run one continuous-target continual-update experiment and persist results.

    Returns a summary dict. Writes per_round.csv, config.json, checkpoint.pt,
    and run.log into out_dir.
    """
    cols = rows
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "run.log")

    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    log(f"=== {exp_label} | seed={seed} | N={N} | rounds={num_rounds} | "
        f"max_iter={max_iter} | {rows}x{cols} in {nx}x{ny}x{nz} | device={DEVICE} ===")

    t0 = time.time()

    # ── Seed + init (matches originals exactly) ──────────────────────────────
    torch.manual_seed(seed)
    W_inits = [torch.rand(rows, cols) * 2 - 1 for _ in range(N)]
    angles = compute_angles(N, DEFAULT_SPACING_DEG)
    angle_degs = [math.degrees(a) for a in angles]

    volume = create_volume(nx, ny, nz)
    biases, scales_list = [], []
    for _ in range(N):
        b, s = create_readout_params()
        biases.append(b)
        scales_list.append(s)

    log(f"  angles(deg)={[round(a,2) for a in angle_degs]}  encoding N={N} ...")
    enc_t0 = time.time()
    volume, biases, scales_list = encode_matrices_jointly(
        volume, W_inits, angles, biases, scales_list,
        rows, cols, DEFAULT_DN_MAX,
        lr=DEFAULT_ENCODE_LR, max_iter=encode_max_iter,
        patience=DEFAULT_ENCODE_PATIENCE,
        convergence_mae=DEFAULT_ENCODE_CONVERGENCE_MAE,
        verbose=False)
    encode_time = time.time() - enc_t0
    log(f"  encoding done in {encode_time:.1f}s")

    # ── Update schedule (reseeded with seed+1000, matches originals) ──────────
    all_positions = [(r, c) for r in range(rows) for c in range(cols)]
    torch.manual_seed(seed + 1000)
    rounds_data = []
    for _ in range(num_rounds):
        round_updates = []
        for _ in range(N):
            perm = torch.randperm(len(all_positions))[:k]
            changed = [all_positions[p] for p in perm]
            new_vals = torch.rand(k) * 2 - 1
            round_updates.append({"changed": changed, "new_vals": new_vals})
        rounds_data.append(round_updates)

    # ── Continual updates ─────────────────────────────────────────────────────
    W_intendeds = [W.clone().to(DEVICE) for W in W_inits]
    cum_mae_history = [[] for _ in range(N)]   # [N][rounds]
    ternary_history = []                       # min ternary acc per round
    round_times = []

    for t in range(num_rounds):
        t_round = time.time()
        for i in range(N):
            rd = rounds_data[t][i]
            volume = multi_targeted_update(
                volume, angles, biases, scales_list,
                update_idx=i,
                changed_indices=rd["changed"],
                new_values=rd["new_vals"],
                W_intendeds=W_intendeds,
                rows=rows, cols=cols, dn_max=DEFAULT_DN_MAX,
                max_iter=max_iter)
            for idx, (r, c) in enumerate(rd["changed"]):
                W_intendeds[i][r, c] = rd["new_vals"][idx]

        with torch.no_grad():
            tern = []
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i],
                                         scales_list[i], rows, cols)
                mae = (W_rec - W_intendeds[i]).abs().mean().item()
                cum_mae_history[i].append(mae)
                tern.append(_bucket_accuracy_ternary(W_rec, W_intendeds[i]))
            ternary_history.append(min(tern))

        rt = time.time() - t_round
        round_times.append(rt)
        if t % log_every == 0 or t == num_rounds - 1:
            per_round = [cum_mae_history[i][t] for i in range(N)]
            log(f"  round {t:3d} | worst={max(per_round):.6f} "
                f"mean={sum(per_round)/N:.6f} | tern={ternary_history[-1]:.4f} | {rt:.1f}s")

    elapsed = time.time() - t0

    # ── Per-round trajectories (over the N matrices) ──────────────────────────
    mae_arr = np.array(cum_mae_history, dtype=np.float64)  # [N, rounds]
    worst_traj = mae_arr.max(axis=0)
    mean_traj = mae_arr.mean(axis=0)
    std_traj = mae_arr.std(axis=0)  # population std (ddof=0) across matrices

    # per_round.csv
    pr_path = os.path.join(out_dir, "per_round.csv")
    with open(pr_path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["round", "worst_mae", "mean_mae", "std_mae"] + [f"m{i}_mae" for i in range(N)]
        w.writerow(header)
        for t in range(num_rounds):
            w.writerow([t, f"{worst_traj[t]:.8f}", f"{mean_traj[t]:.8f}",
                        f"{std_traj[t]:.8f}"] + [f"{mae_arr[i, t]:.8f}" for i in range(N)])

    # final readouts for checkpoint
    W_readouts = []
    with torch.no_grad():
        for i in range(N):
            W_readouts.append(
                readout_at_angle(volume, angles[i], biases[i], scales_list[i],
                                 rows, cols).cpu())

    final_worst = float(worst_traj[-1])
    final_mean = float(mean_traj[-1])
    vram = _vram_mb()

    summary = {
        "exp_label": exp_label,
        "seed": int(seed),
        "N": int(N),
        "num_rounds": int(num_rounds),
        "max_iter": int(max_iter),
        "rows": int(rows), "cols": int(cols),
        "nx": int(nx), "ny": int(ny), "nz": int(nz),
        "k": int(k),
        "angles_deg": [round(a, 4) for a in angle_degs],
        "spacing_deg": float(DEFAULT_SPACING_DEG),
        "dn_max": float(DEFAULT_DN_MAX),
        "encode_lr": float(DEFAULT_ENCODE_LR),
        "encode_max_iter": int(encode_max_iter),
        "target_type": "continuous",
        "final_worst_mae": final_worst,
        "final_mean_mae": final_mean,
        "final_std_mae": float(std_traj[-1]),
        "final_ternary_acc": float(ternary_history[-1]),
        "per_matrix_final_mae": [float(mae_arr[i, -1]) for i in range(N)],
        "avg_round_time_s": float(np.mean(round_times)),
        "encode_time_s": float(encode_time),
        "wall_time_s": float(elapsed),
        "vram_mb": float(vram),
        "torch_version": torch.__version__,
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    # config.json (audit record)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # checkpoint.pt (with W_readout, per spec)
    torch.save({
        "summary": summary,
        "volume": volume.detach().cpu(),
        "W_intendeds": [W.cpu() for W in W_intendeds],
        "W_readouts": W_readouts,
        "biases": [b.detach().cpu() for b in biases],
        "scales": [s.detach().cpu() for s in scales_list],
        "cum_mae_history": cum_mae_history,
        "worst_traj": worst_traj.tolist(),
        "mean_traj": mean_traj.tolist(),
        "std_traj": std_traj.tolist(),
        "ternary_history": ternary_history,
        "round_times": round_times,
    }, os.path.join(out_dir, "checkpoint.pt"))

    log(f"  FINAL worst_mae={final_worst:.6f} mean_mae={final_mean:.6f} "
        f"tern={summary['final_ternary_acc']:.4f} | wall={elapsed:.1f}s vram={vram:.0f}MB")

    del volume
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary
