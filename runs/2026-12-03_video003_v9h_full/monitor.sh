#!/usr/bin/env bash
set -eu
o="$PWD/outputs/video003_v9h_full"
while [ ! -f "$o/pipeline.status" ]; do sleep 30; done
if [ "$(cat "$o/pipeline.status")" != 0 ]; then
    echo "Pipeline failed; inspect pipeline.log, stage logs and status files." > "$o/final_status.txt"
    exit 1
fi
if [ ! -f "$o/verification.json" ]; then
    python -B runs/2026-12-03_video003_v9h_full/verify.py > "$o/verify_monitor.log" 2>&1
fi
echo "Both videos and frame verification completed." > "$o/final_status.txt"
