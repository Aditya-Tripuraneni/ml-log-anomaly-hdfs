#!/usr/bin/env bash
# Unattended LSTM pipeline for grace.cas.mcmaster.ca (run from the repo root).
# Progress: logs/run_all.log. Per-step output: logs/<step>.log.
# On finish, logs/DONE or logs/FAILED is written.
# Resume from a later step with e.g.: START_AT=cv bash scripts/mcmaster/run_all.sh
set -euo pipefail

START_AT="${START_AT:-tests}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hdfs

mkdir -p logs
rm -f logs/DONE logs/FAILED

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a logs/run_all.log; }

# The server is shared: use one GPU, the one with the least memory in use,
# unless the caller already picked one.
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | sort -t, -k2 -n | head -n1 | cut -d, -f1 | tr -d ' ')
    export CUDA_VISIBLE_DEVICES
fi
log "Using GPU ${CUDA_VISIBLE_DEVICES}"

# Run one step, logging its output; record the failure and stop if it fails.
started=0
run_step() {
    local name="$1"; shift
    [ "$name" = "$START_AT" ] && started=1
    if [ "$started" -eq 0 ]; then
        log "SKIP  $name (START_AT=$START_AT)"
        return
    fi
    log "START $name: $*"
    if "$@" > "logs/${name}.log" 2>&1; then
        log "END   $name (ok)"
    else
        log "FAIL  $name -- see logs/${name}.log"
        echo "$name" > logs/FAILED
        exit 1
    fi
}

run_step tests python -m pytest -q
run_step tune  python scripts/tune_deeplog_lstm.py   # resumable: skips finished configs
run_step final python scripts/run_deeplog_lstm.py --params results/metrics/deeplog_lstm_tuning.json
run_step cv    python scripts/run_deeplog_lstm_cv.py
run_step ci    python scripts/run_confidence_intervals.py

if [ "$started" -eq 0 ]; then
    log "Unknown START_AT=$START_AT (use tests|tune|final|cv|ci)"
    echo "START_AT" > logs/FAILED
    exit 1
fi

date '+%Y-%m-%d %H:%M:%S' > logs/DONE
log "All steps finished."
