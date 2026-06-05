"""Reproduce the K=3/K=4 tables with the canonical fix3 modal-FFT readout.

The local cylindrical_bpm_krot.py IS the modal-FFT forward model committed at
e5c0834 (blob 348c862…) — the same code the original fix3-restore runner imported
as a "patched" module. No separate patched copy is needed here.

Output goes to $RESULTS_DIR/fix3/runs (default ~/results/paper2_cylindrical/fix3/runs);
override with the RESULTS_DIR environment variable."""
import os, sys, json, time, itertools
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)   # config.py + cylindrical_bpm_krot.py live alongside this script

from config import SEED, VOXEL_SIZE, DTYPE_REAL
import cylindrical_bpm_krot as krot

make_input_field = krot.make_input_field
bpm_forward = krot.bpm_forward
readout_weights = krot.readout_weights
create_volume = krot.create_volume
encode = krot.encode_multi_matrix_krot
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.expanduser("~/results/paper2_cylindrical/fix3"))
OUT = os.path.join(RESULTS_DIR, "runs")
ROWS, COLS = 32, 32


def allocate_modes(n, kadd):
    if kadd == 1:
        return [(m,) for m in range(1, n + 1)]
    s = 1
    while s ** kadd < n:
        s += 1
    return list(itertools.product(range(1, s + 1), repeat=kadd))[:n]


def reload_verify(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    K = ck["k_rot"]; vs = ck["volume_shape"]
    V = ck["volume"].cuda().to(DTYPE_REAL); V.requires_grad_(False)
    n_r = vs[0]; r_max = n_r * VOXEL_SIZE; n_thetas = list(vs[1:K + 1])
    biases = ck["biases"]; scales = ck["scales"]; modes = ck["mode_tuples"]; Wt = ck["W_intended"]
    maes = []
    with torch.no_grad():
        for i, mt in enumerate(modes):
            E_in = make_input_field(n_r, n_thetas, (0,) + tuple(mt), r_max, "cuda")
            E_out = bpm_forward(V, E_in, r_max)
            W = readout_weights(E_out, biases[i].cuda(), scales[i].cuda(), ROWS, COLS, K, mode_tuple=mt)
            maes.append((W - Wt[i].cuda()).abs().mean().item())
    return max(maes), sum(maes) / len(maes)


def run_one(k_rot, N, vshape, chunk, table):
    rid = f"{k_rot}R-N{N}"; rd = os.path.join(OUT, rid); os.makedirs(rd, exist_ok=True)
    n_r = vshape[0]; r_max = n_r * VOXEL_SIZE
    torch.manual_seed(SEED)
    Wt = [2 * torch.rand(ROWS, COLS) - 1 for _ in range(N)]
    modes = allocate_modes(N, k_rot - 1)
    V = create_volume(tuple(vshape))
    print(f"\n=== {rid} vol={vshape} chunk={chunk} table={table} ===")
    t0 = time.time()
    res = encode(Wt, modes, V, r_max, max_iter=3000, patience=800, dn_max=0.1, chunk_size=chunk)
    wall = time.time() - t0
    ck = {"volume": res["best_volume"].cpu(), "biases": torch.stack(res["best_biases"]).cpu(),
          "scales": torch.stack(res["best_scales"]).cpu(), "W_intended": torch.stack(Wt),
          "mode_tuples": modes, "volume_shape": vshape, "k_rot": k_rot,
          "best_worst_mae": res["best_worst_mae"], "best_mean_mae": res["best_mean_mae"]}
    cp = os.path.join(rd, "checkpoint.pt"); torch.save(ck, cp)
    rlw, rlm = reload_verify(cp)
    dpct = 100 * (res["best_worst_mae"] - table) / table
    rec = {"run_id": rid, "k_rot": k_rot, "n_matrices": N, "volume_shape": vshape, "chunk_size": chunk,
           "table_worst": table, "current_worst_mae": res["best_worst_mae"], "current_mean_mae": res["best_mean_mae"],
           "reload_worst_mae": rlw, "reload_reproduces_metric": bool(abs(rlw - res["best_worst_mae"]) <= max(1e-4, 0.1 * res["best_worst_mae"])),
           "pct_diff_vs_table": round(dpct, 1), "matches_table_within_10pct": bool(abs(dpct) <= 10),
           "iters_completed": res["iters_completed"], "wall_time_s": round(wall, 1)}
    print(f"  {rid}: best {res['best_worst_mae']:.4f} vs table {table} ({dpct:+.0f}%)  reload_ok={rec['reload_reproduces_metric']}  match={rec['matches_table_within_10pct']}")
    return rec


CONFIGS = {
    "gate": [(3, 4,  [64, 128, 16, 16, 16],     1, 0.0106)],
    "k3":   [(3, 1,  [64, 128, 16, 16, 16],     1, 0.0185),
             (3, 8,  [64, 128, 16, 16, 16],     1, 0.0100),
             (3, 16, [64, 128, 16, 16, 16],     1, 0.0100),
             (3, 25, [64, 128, 16, 16, 16],     1, 0.0100)],
    "k4":   [(4, 8,  [64, 128, 12, 12, 12, 16], 1, 0.0100)],
    # --- top-up points (complete the K=3/K=4 curves; same e5c0834 code) ---
    "k4n1":  [(4, 1,   [64, 128, 12, 12, 12, 16], 1,  0.0198)],   # within capacity
    "k4n27": [(4, 27,  [64, 128, 12, 12, 12, 16], 1,  0.0100)],   # within capacity (s=3 grid)
    "k3n50": [(3, 50,  [64, 128, 16, 16, 16],     10, 0.1451)],   # ABOVE C=49 -> aliasing (expected degraded)
    "k3n100":[(3, 100, [64, 128, 16, 16, 16],     10, 0.1206)],   # ABOVE C=49 -> aliasing (expected degraded)
}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "gate"
    os.makedirs(OUT, exist_ok=True)
    cfgs = CONFIGS[which] if which in CONFIGS else sum(CONFIGS.values(), [])
    results = []
    for c in cfgs:
        results.append(run_one(*c))
        allr = []
        if os.path.exists(os.path.join(OUT, "results.json")):
            allr = json.load(open(os.path.join(OUT, "results.json")))
        allr = [r for r in allr if r["run_id"] != results[-1]["run_id"]] + [results[-1]]
        json.dump(allr, open(os.path.join(OUT, "results.json"), "w"), indent=2)
    open(os.path.join(OUT, f".done_{which}"), "w").close()
    print(f"\n{which.upper()}_DONE")
