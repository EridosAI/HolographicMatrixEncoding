"""
run_fu6b_multiseed.py — FU-6B (128x128 N=4 4-bit, 200 rounds) multi-seed replication.

Usage:
    python run_fu6b_multiseed.py --seed 43 [--rounds 200] [--max-iter 350]

Writes to <outroot>/fu6b_seed_<seed>/ (config.json, per_round.csv, checkpoint.pt, run.log).
"""
import argparse
import os
from fu6b_core import run_fu6b_experiment

DEFAULT_OUTROOT = os.environ.get("MULTISEED_ROOT", os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--max-iter", type=int, default=350)
    ap.add_argument("--outroot", type=str, default=DEFAULT_OUTROOT)
    args = ap.parse_args()
    out_dir = os.path.join(args.outroot, f"fu6b_seed_{args.seed}")
    s = run_fu6b_experiment(seed=args.seed, num_rounds=args.rounds, max_iter=args.max_iter,
                            out_dir=out_dir, log_every=20)
    print(f"[fu6b] seed={args.seed} done: worst={s['final_worst_mae']:.6f} "
          f"4bit={s['final_4bit_acc']:.4f} tern={s['final_ternary_acc']:.4f}")


if __name__ == "__main__":
    main()
