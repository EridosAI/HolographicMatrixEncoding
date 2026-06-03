"""
n_scaling_wrapper.py — Wide-volume N-scaling replication (WV-4A/WV-4B), seed-parameterised.

Reference config (run_wide_volume.py::run_group4, chosen_iter=100):
    WV-4A : N=2, num_rounds=50, max_iter=100, 32x32 in 256x256x32, continuous.
    WV-4B : N=4, num_rounds=50, max_iter=100, 32x32 in 256x256x32, continuous.
This is identical to FU-6A except (N, num_rounds): FU-6A is N=4/200 rounds.

Usage:
    python n_scaling_wrapper.py --seed 42 --N 2
    python n_scaling_wrapper.py --seed 42 --N 4

Writes results to <outroot>/wv_n<N>_seed_<seed>/.
"""
import argparse
import os
from replication_core import run_continual_experiment

DEFAULT_OUTROOT = os.environ.get("MULTISEED_ROOT", os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--N", type=int, required=True, choices=[2, 4])
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--outroot", type=str, default=DEFAULT_OUTROOT)
    args = ap.parse_args()

    label = "WV-4A" if args.N == 2 else "WV-4B"
    out_dir = os.path.join(args.outroot, f"wv_n{args.N}_seed_{args.seed}")
    s = run_continual_experiment(
        N=args.N, num_rounds=args.rounds, max_iter=args.max_iter, seed=args.seed,
        out_dir=out_dir, exp_label=label, rows=32, nx=256, ny=256, nz=32, k=5,
        log_every=10)
    print(f"[n_scaling] {label} N={args.N} seed={args.seed} done: "
          f"worst_mae={s['final_worst_mae']:.6f} mean_mae={s['final_mean_mae']:.6f}")


if __name__ == "__main__":
    main()
