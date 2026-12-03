#!/usr/bin/env bash
set -eu
r="$PWD/runs/2026-12-03_video003_v9h_full"
o="$PWD/outputs/video003_v9h_full"
while [ ! -f "$o/frames.status" ]; do sleep 5; done
test "$(cat "$o/frames.status")" = 0
bash "$r/job.sh" detect > "$o/detect.log" 2>&1
echo 0 > "$o/detect.status"
python -Bu "$r/sequence.py" > "$o/sequence.log" 2>&1
bash runss/2026-12-02_golden_d_v9h/run.sh check > "$o/v9h_check.log" 2>&1
bash "$r/v9_batch.sh" 290 792 > "$o/v9hlater.log" 2>&1
while [ ! -f "$o/v9hfirst_retry.status" ]; do sleep 10; done
test "$(cat "$o/v9hfirst_retry.status")" = 0
mkdir -p "$o"/{raw_frames,standing_frames}
py=$(python -Bc "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$o/tmp" MPLCONFIGDIR="$o/cache" XDG_CACHE_HOME="$o/cache" NUMBA_CACHE_DIR="$o/cache"
"$py" -Bu "$r/finalize.py" > "$o/finalize.log" 2>&1
python -B "$r/verify.py" > "$o/verify.log" 2>&1
