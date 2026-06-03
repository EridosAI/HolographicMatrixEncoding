"""
Paper 1 Follow-Up — Remaining Groups (6, 7, 8) + re-run analysis/figures.

Picks up where run_followup.py left off after it skipped Groups 6-8
due to time gating. Reads Group 1 results to determine g1_max_iter.

Usage:
  python run_followup_remaining.py
"""

import os
import sys
import csv
import time
import traceback
from datetime import datetime

# Must run from the project directory
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

# Import everything from run_followup
from run_followup import (
    log, RESULTS_DIR,
    run_group6, run_group7, run_group8,
    run_group4_analysis, run_group5_figures,
    write_summary, get_vram_mb,
)
import torch
from config import DEVICE


def load_g1_max_iter():
    """Read Group 1 CSV to determine which max_iter was used."""
    csv_path = os.path.join(RESULTS_DIR, "group1_128x128_push.csv")
    if not os.path.exists(csv_path):
        log("WARNING: group1_128x128_push.csv not found — defaulting to max_iter=350")
        return 350

    with open(csv_path) as f:
        reader = list(csv.DictReader(f))

    # If only FU-1A exists, FU-1A passed 95% → use 200
    # If FU-1B also exists, FU-1A failed → use 350
    exp_ids = [r["exp_id"] for r in reader]

    if "FU-1B" in exp_ids:
        # FU-1A didn't hit 95%, fell back to 350
        log("Group 1 used FU-1B (350 iter) — g1_max_iter=350")
        return 350
    else:
        # FU-1A was sufficient
        fu1a = [r for r in reader if r["exp_id"] == "FU-1A"][0]
        acc = float(fu1a["final_4bit_acc"])
        if acc > 0.95:
            log(f"Group 1 FU-1A hit {acc*100:.1f}% > 95% — g1_max_iter=200")
            return 200
        else:
            # FU-1A didn't pass but FU-1B wasn't run? Shouldn't happen, but use 350
            log(f"Group 1 FU-1A at {acc*100:.1f}% but no FU-1B — defaulting g1_max_iter=350")
            return 350


def load_existing_results():
    """Load results from the first run's CSVs to feed into summary."""
    all_results = {}

    # Group 1
    csv_path = os.path.join(RESULTS_DIR, "group1_128x128_push.csv")
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in ["worst_mae", "final_4bit_acc", "final_ternary_acc",
                       "avg_round_time_s", "wall_time_s", "vram_mb"]:
                if k in r:
                    r[k] = float(r[k])
            for k in ["matrix_size", "N", "max_iter"]:
                if k in r:
                    r[k] = int(r[k])
        all_results["group1"] = rows

    # Group 2
    csv_path = os.path.join(RESULTS_DIR, "group2_256x256_n4.csv")
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in ["worst_mae", "final_4bit_acc", "final_ternary_acc",
                       "avg_round_time_s", "wall_time_s", "vram_mb"]:
                if k in r:
                    r[k] = float(r[k])
            for k in ["matrix_size", "N", "max_iter"]:
                if k in r:
                    r[k] = int(r[k])
        all_results["group2"] = rows

    # Group 3
    csv_path = os.path.join(RESULTS_DIR, "group3_512x512.csv")
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in ["worst_mae", "final_4bit_acc", "final_ternary_acc",
                       "avg_round_time_s", "wall_time_s", "vram_mb"]:
                if k in r:
                    r[k] = float(r[k])
            for k in ["matrix_size", "N", "max_iter", "pixels_per_weight",
                       "num_rounds_completed"]:
                if k in r:
                    r[k] = int(r[k])
        all_results["group3"] = rows

    # Group 6 (already completed in first run)
    csv_path = os.path.join(RESULTS_DIR, "group6_stability.csv")
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in ["worst_mae", "final_4bit_acc", "final_ternary_acc",
                       "avg_round_time_s", "wall_time_s", "vram_mb"]:
                if k in r and r[k] != "":
                    r[k] = float(r[k])
            for k in ["matrix_size", "N", "max_iter", "num_rounds"]:
                if k in r and r[k] != "":
                    r[k] = int(r[k])
        all_results["group6"] = rows

    return all_results


def main():
    t_start = time.time()
    log("\n" + "=" * 60)
    log("Paper 1 Follow-Up — REMAINING GROUPS (6, 7, 8)")
    log(f"Device: {DEVICE}")
    log(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 60)

    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name()}")
        torch.cuda.reset_peak_memory_stats()

    # Load existing results from first run
    all_results = load_existing_results()
    log(f"Loaded existing results: {list(all_results.keys())}")

    # Determine g1_max_iter
    g1_max_iter = load_g1_max_iter()

    def elapsed_h():
        return (time.time() - t_start) / 3600

    def try_run(name, func, *args, **kwargs):
        attempt = 0
        while attempt < 2:
            try:
                result = func(*args, **kwargs)
                log(f"\n{name} complete. Elapsed: {elapsed_h():.2f}h")
                return result
            except Exception as e:
                attempt += 1
                log(f"{name} FAILED (attempt {attempt}): {e}")
                traceback.print_exc()
                if attempt >= 2:
                    log(f"{name} failed after 2 attempts — moving on")
                    return None
        return None

    # ── Group 6: SKIPPED — already completed in first run ────────────
    log("Group 6: loading from existing CSV (already completed in first run)")

    # ── Group 7: Depth sweep ─────────────────────────────────────────
    result = try_run("Group 7", run_group7)
    if result is not None:
        all_results["group7"] = result

    # ── Group 8: Intermediate scaling ────────────────────────────────
    result = try_run("Group 8", run_group8)
    if result is not None:
        all_results["group8"] = result

    # ── Group 4: Scaling law analysis (re-run with all data) ─────────
    scaling_data = try_run("Group 4 (analysis)", run_group4_analysis)
    if scaling_data is not None:
        all_results["group4"] = scaling_data

    # ── Group 5: Figures (re-run with all data) ──────────────────────
    try_run("Group 5 (figures)", run_group5_figures, scaling_data or [])

    # ── Summary ──────────────────────────────────────────────────────
    write_summary(all_results)

    total_time = time.time() - t_start
    log(f"\n{'='*60}")
    log(f"REMAINING GROUPS DONE. Time: {total_time/3600:.2f}h")
    log(f"{'='*60}")


if __name__ == "__main__":
    main()
