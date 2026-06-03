#!/bin/bash
# Master driver for the multi-seed replication batch.
# Runs all 11 jobs sequentially with one retry each (fix-twice-then-skip).
# A failing job is logged and SKIPPED so it never blocks the rest.
# Order: FU-6A seed=42 (reproducibility anchor) -> all 6 N-scaling (cheap,
# banks claim 2 early) -> FU-6A seeds 43..46 (the long stability variance tail).

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
export PAPER1_ROOT="${PAPER1_ROOT:-$(dirname "$SCRIPT_DIR")}"
export MULTISEED_ROOT="${MULTISEED_ROOT:-$SCRIPT_DIR}"
export PYTHONWARNINGS="ignore"
MASTER_LOG="$SCRIPT_DIR/master.log"
DONE_FLAG="$SCRIPT_DIR/BATCH_DONE"
rm -f "$DONE_FLAG"

run_job () {
  local desc="$1"; shift
  for attempt in 1 2; do
    echo "[$(date '+%F %T')] START $desc (attempt $attempt): python3 $*" >> "$MASTER_LOG"
    if python3 "$@" >> "$MASTER_LOG" 2>&1; then
      echo "[$(date '+%F %T')] OK    $desc" >> "$MASTER_LOG"
      return 0
    fi
    echo "[$(date '+%F %T')] FAIL  $desc (attempt $attempt)" >> "$MASTER_LOG"
  done
  echo "[$(date '+%F %T')] SKIP  $desc after 2 attempts" >> "$MASTER_LOG"
  return 1
}

echo "[$(date '+%F %T')] ============ BATCH START ============" >> "$MASTER_LOG"

run_job "fu6a_seed42" run_multiseed.py --seed 42

for s in 42 43 44; do
  run_job "wv_n2_seed${s}" n_scaling_wrapper.py --seed "$s" --N 2
  run_job "wv_n4_seed${s}" n_scaling_wrapper.py --seed "$s" --N 4
done

for s in 43 44 45 46; do
  run_job "fu6a_seed${s}" run_multiseed.py --seed "$s"
done

echo "[$(date '+%F %T')] ============ BATCH DONE  ============" >> "$MASTER_LOG"
touch "$DONE_FLAG"
