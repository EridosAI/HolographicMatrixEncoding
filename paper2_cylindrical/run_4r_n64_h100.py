"""4R-N64 headline run on H100 with the restored fix3 modal readout (e5c0834).
Self-contained: needs only config.py + cylindrical_bpm_krot.py in the same dir."""
import sys, os, time, itertools, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
from config import SEED, VOXEL_SIZE, DTYPE_REAL
import cylindrical_bpm_krot as k

# Output dir: $RESULTS_DIR/4R-N64 (default ~/results/paper2_cylindrical/4R-N64)
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.expanduser("~/results/paper2_cylindrical"))
OUT = os.path.join(RESULTS_DIR, "4R-N64")
os.makedirs(OUT, exist_ok=True)
ROWS, COLS = 32, 32

N = 64
vshape = (64, 128, 12, 12, 12, 16)
n_r = vshape[0]
r_max = n_r * VOXEL_SIZE

torch.manual_seed(SEED)
W_targets = [2 * torch.rand(ROWS, COLS) - 1 for _ in range(N)]
s = 1
while s ** 3 < N:
    s += 1
modes = list(itertools.product(range(1, s + 1), repeat=3))[:N]   # s=4 -> {1..4}^3 = 64
print(f"4R-N64 | vol={vshape} | s={s} modes={modes[:3]}...{modes[-1]} | seed={SEED}", flush=True)

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
V = k.create_volume(vshape)
t0 = time.time()
res = k.encode_multi_matrix_krot(W_targets, modes, V, r_max,
                                 max_iter=3000, patience=800, dn_max=0.1,
                                 chunk_size=1, verbose=True)
wall = time.time() - t0
peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0

ckpt = {"volume": res["best_volume"].cpu(),
        "biases": torch.stack(res["best_biases"]).cpu(),
        "scales": torch.stack(res["best_scales"]).cpu(),
        "W_intended": torch.stack(W_targets), "mode_tuples": modes,
        "volume_shape": list(vshape), "k_rot": 4,
        "best_worst_mae": res["best_worst_mae"], "best_mean_mae": res["best_mean_mae"]}
cp = os.path.join(OUT, "4R-N64_checkpoint.pt")
torch.save(ckpt, cp)

# reload-verify with the modal readout
ck = torch.load(cp, map_location="cuda", weights_only=False)
Vr = ck["volume"].cuda().to(DTYPE_REAL); Vr.requires_grad_(False)
maes = []
with torch.no_grad():
    for i, mt in enumerate(modes):
        E_in = k.make_input_field(n_r, list(vshape[1:5]), (0,) + tuple(mt), r_max, "cuda")
        E_out = k.bpm_forward(Vr, E_in, r_max)
        Wr = k.readout_weights(E_out, ck["biases"][i].cuda(), ck["scales"][i].cuda(),
                               ROWS, COLS, 4, mode_tuple=mt)
        maes.append((Wr - ck["W_intended"][i].cuda()).abs().mean().item())
rl_worst, rl_mean = max(maes), sum(maes) / len(maes)

result = {"run_id": "4R-N64", "k_rot": 4, "n_matrices": N, "volume_shape": list(vshape),
          "table_worst": 0.0100, "best_worst_mae": res["best_worst_mae"],
          "best_mean_mae": res["best_mean_mae"], "reload_worst_mae": rl_worst,
          "reload_reproduces_metric": bool(abs(rl_worst - res["best_worst_mae"]) <= max(1e-4, 0.10 * res["best_worst_mae"])),
          "pct_diff_vs_table": round(100 * (res["best_worst_mae"] - 0.0100) / 0.0100, 1),
          "matches_table_within_10pct": bool(abs(res["best_worst_mae"] - 0.0100) <= 0.0010),
          "iters_completed": res["iters_completed"], "wall_time_s": round(wall, 1),
          "peak_gpu_gb": round(peak, 2)}
json.dump(result, open(os.path.join(OUT, "4R-N64_result.json"), "w"), indent=2)
print(f"\n4R-N64 best worst_MAE {res['best_worst_mae']:.4f} (table 0.0100) | "
      f"reload {rl_worst:.4f} ok={result['reload_reproduces_metric']} | "
      f"peak {peak:.1f}GB | wall {wall:.0f}s", flush=True)
open(os.path.join(OUT, ".done"), "w").close()
print("4R-N64_DONE", flush=True)
