"""
run_multiseed.py — FU-6A 200-round stability replication, seed-parameterised.

FU-6A reference config (run_followup.py::run_group6, continuous branch):
    N=4, num_rounds=200, max_iter=100, 32x32 matrix in 256x256x32 volume.

Usage:
    python run_multiseed.py --seed 42 [--rounds 200] [--outroot DIR]

Writes results to <outroot>/fu6a_seed_<seed>/.
"""
import argparse
import os
from replication_core import run_continual_experiment

DEFAULT_OUTROOT = os.environ.get("MULTISEED_ROOT", os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--outroot", type=str, default=DEFAULT_OUTROOT)
    args = ap.parse_args()

    out_dir = os.path.join(args.outroot, f"fu6a_seed_{args.seed}")
    s = run_continual_experiment(
        N=4, num_rounds=args.rounds, max_iter=args.max_iter, seed=args.seed,
        out_dir=out_dir, exp_label="FU-6A", rows=32, nx=256, ny=256, nz=32, k=5,
        log_every=20)
    print(f"[run_multiseed] seed={args.seed} done: "
          f"worst_mae={s['final_worst_mae']:.6f} mean_mae={s['final_mean_mae']:.6f}")


if __name__ == "__main__":
    main()
