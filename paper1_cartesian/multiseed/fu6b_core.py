"""
fu6b_core.py — Faithful, seed-parameterised reimplementation of FU-6B
(128x128 N=4 4-bit, 200 rounds) from run_followup.py::run_group6 (4-bit branch).

Kept separate from replication_core.py (the validated continuous FU-6A path) so the
4-bit RNG handling cannot regress the earlier work. The numpy Generator is used for
BOTH the 4-bit weight inits and the per-round update values, interleaved with torch's
randperm — replicated in the exact order of the original to preserve bit-identity.
LEVELS_4BIT / generate_4bit_matrix / bucket_accuracy_* are copied verbatim from
run_followup.py to avoid that module's import-time os.makedirs side effects.

No CUDA determinism flags are set (per spec).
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

# ── Verbatim copies from run_followup.py ─────────────────────────────────────
LEVELS_4BIT = np.linspace(-1, 1, 16)


def generate_4bit_matrix(rows, cols, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    W = rng.choice(LEVELS_4BIT, size=(rows, cols))
    return torch.tensor(W, dtype=DTYPE_REAL)


def bucket_accuracy_4bit(W_readout, W_intended, levels=None):
    if levels is None:
        levels = LEVELS_4BIT
    levels = np.asarray(levels, dtype=np.float64)
    W_r = W_readout.detach().cpu().numpy().astype(np.float64)
    W_i = W_intended.detach().cpu().numpy().astype(np.float64)
    idx_r = np.argmin(np.abs(W_r[..., None] - levels), axis=-1)
    idx_i = np.argmin(np.abs(W_i[..., None] - levels), axis=-1)
    return float((idx_r == idx_i).mean())


def bucket_accuracy_ternary(W_readout, W_intended):
    W_r = W_readout.detach().cpu().numpy().astype(np.float64)
    W_i = W_intended.detach().cpu().numpy().astype(np.float64)
    cls_r = np.where(W_r > 0.5, 1.0, np.where(W_r < -0.5, -1.0, 0.0))
    cls_i = np.where(W_i > 0.5, 1.0, np.where(W_i < -0.5, -1.0, 0.0))
    return float((cls_r == cls_i).mean())


def _vram_mb():
    return torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0


def run_fu6b_experiment(*, seed, num_rounds=200, max_iter=350, out_dir,
                        rows=128, N=4, nx=256, ny=256, nz=32, k=5,
                        encode_max_iter=750, log_every=10):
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

    log(f"=== FU-6B | seed={seed} | N={N} | rounds={num_rounds} | max_iter={max_iter} "
        f"| {rows}x{cols} in {nx}x{ny}x{nz} | 4-bit | device={DEVICE} ===")
    t0 = time.time()

    # ── Seed + 4-bit inits (matches run_group6 4-bit branch exactly) ─────────
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    W_inits = [generate_4bit_matrix(rows, cols, rng) for _ in range(N)]
    angles = compute_angles(N, DEFAULT_SPACING_DEG)
    angle_degs = [math.degrees(a) for a in angles]

    volume = create_volume(nx, ny, nz)
    biases, scales_list = [], []
    for _ in range(N):
        b, s = create_readout_params()
        biases.append(b)
        scales_list.append(s)

    log(f"  angles(deg)={[round(a,2) for a in angle_degs]}  encoding N={N} (128x128)...")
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

    # ── Update schedule (reseed torch; numpy rng continues) ──────────────────
    all_positions = [(r, c) for r in range(rows) for c in range(cols)]
    torch.manual_seed(seed + 1000)
    rounds_data = []
    for _ in range(num_rounds):
        round_updates = []
        for _ in range(N):
            perm = torch.randperm(len(all_positions))[:k]
            changed = [all_positions[p] for p in perm]
            new_vals = torch.tensor(rng.choice(LEVELS_4BIT, size=(k,)), dtype=DTYPE_REAL)
            round_updates.append({"changed": changed, "new_vals": new_vals})
        rounds_data.append(round_updates)

    # ── Continual updates ─────────────────────────────────────────────────────
    W_intendeds = [W.clone().to(DEVICE) for W in W_inits]
    cum_mae_history = [[] for _ in range(N)]
    acc_4bit_history, acc_ternary_history = [], []
    round_times = []

    for t in range(num_rounds):
        t_round = time.time()
        for i in range(N):
            rd = rounds_data[t][i]
            volume = multi_targeted_update(
                volume, angles, biases, scales_list,
                update_idx=i, changed_indices=rd["changed"],
                new_values=rd["new_vals"], W_intendeds=W_intendeds,
                rows=rows, cols=cols, dn_max=DEFAULT_DN_MAX, max_iter=max_iter)
            for idx, (r, c) in enumerate(rd["changed"]):
                W_intendeds[i][r, c] = rd["new_vals"][idx]

        with torch.no_grad():
            accs4, accst = [], []
            for i in range(N):
                W_rec = readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols)
                cum_mae_history[i].append((W_rec - W_intendeds[i]).abs().mean().item())
                accs4.append(bucket_accuracy_4bit(W_rec, W_intendeds[i]))
                accst.append(bucket_accuracy_ternary(W_rec, W_intendeds[i]))
            acc_4bit_history.append(min(accs4))
            acc_ternary_history.append(min(accst))

        rt = time.time() - t_round
        round_times.append(rt)
        if t % log_every == 0 or t == num_rounds - 1:
            pr = [cum_mae_history[i][t] for i in range(N)]
            log(f"  round {t:3d} | worst={max(pr):.6f} mean={sum(pr)/N:.6f} "
                f"| 4bit={acc_4bit_history[-1]:.4f} tern={acc_ternary_history[-1]:.4f} | {rt:.1f}s")

    elapsed = time.time() - t0

    mae_arr = np.array(cum_mae_history, dtype=np.float64)  # [N, rounds]
    worst_traj = mae_arr.max(axis=0)
    mean_traj = mae_arr.mean(axis=0)
    std_traj = mae_arr.std(axis=0)

    pr_path = os.path.join(out_dir, "per_round.csv")
    with open(pr_path, "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["round", "worst_mae", "mean_mae", "std_mae",
                       "acc_4bit", "acc_ternary"] + [f"m{i}_mae" for i in range(N)])
        for t in range(num_rounds):
            wcsv.writerow([t, f"{worst_traj[t]:.8f}", f"{mean_traj[t]:.8f}", f"{std_traj[t]:.8f}",
                           f"{acc_4bit_history[t]:.8f}", f"{acc_ternary_history[t]:.8f}"]
                          + [f"{mae_arr[i, t]:.8f}" for i in range(N)])

    W_readouts = []
    with torch.no_grad():
        for i in range(N):
            W_readouts.append(readout_at_angle(volume, angles[i], biases[i], scales_list[i], rows, cols).cpu())

    summary = {
        "exp_label": "FU-6B", "seed": int(seed), "N": int(N),
        "num_rounds": int(num_rounds), "max_iter": int(max_iter),
        "rows": int(rows), "cols": int(cols), "nx": int(nx), "ny": int(ny), "nz": int(nz), "k": int(k),
        "angles_deg": [round(a, 4) for a in angle_degs], "spacing_deg": float(DEFAULT_SPACING_DEG),
        "dn_max": float(DEFAULT_DN_MAX), "encode_lr": float(DEFAULT_ENCODE_LR),
        "encode_max_iter": int(encode_max_iter), "target_type": "4-bit",
        "final_worst_mae": float(worst_traj[-1]), "final_mean_mae": float(mean_traj[-1]),
        "final_std_mae": float(std_traj[-1]),
        "final_4bit_acc": float(acc_4bit_history[-1]), "final_ternary_acc": float(acc_ternary_history[-1]),
        "per_matrix_final_mae": [float(mae_arr[i, -1]) for i in range(N)],
        "avg_round_time_s": float(np.mean(round_times)), "encode_time_s": float(encode_time),
        "wall_time_s": float(elapsed), "vram_mb": float(_vram_mb()),
        "torch_version": torch.__version__, "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(summary, f, indent=2)

    torch.save({
        "summary": summary, "volume": volume.detach().cpu(),
        "W_intendeds": [W.cpu() for W in W_intendeds], "W_readouts": W_readouts,
        "biases": [b.detach().cpu() for b in biases], "scales": [s.detach().cpu() for s in scales_list],
        "cum_mae_history": cum_mae_history, "worst_traj": worst_traj.tolist(),
        "mean_traj": mean_traj.tolist(), "std_traj": std_traj.tolist(),
        "acc_4bit_history": acc_4bit_history, "acc_ternary_history": acc_ternary_history,
        "round_times": round_times,
    }, os.path.join(out_dir, "checkpoint.pt"))

    log(f"  FINAL worst_mae={summary['final_worst_mae']:.6f} 4bit={summary['final_4bit_acc']:.4f} "
        f"tern={summary['final_ternary_acc']:.4f} | wall={elapsed:.1f}s vram={summary['vram_mb']:.0f}MB")

    del volume
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
