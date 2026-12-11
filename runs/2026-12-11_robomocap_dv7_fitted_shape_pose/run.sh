#!/usr/bin/env bash
set -euo pipefail
root="$PWD"
run="$root/runs/2026-12-11_robomocap_dv7_fitted_shape_pose"
out="$root/outputs/robomocap_dv7_fitted_shape_pose_20261211"
mkdir -p "$out"/{tmp,cache,execution,body}
body_python=$(python -Bc 'import json; print(json.load(open("configs/pipeline.head01.developer.json"))["paths"]["body_python"])')
sapiens_python="$root/../miniconda3/envs/stereo-hand-fusion/bin/python"
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"
export TORCH_HOME="$out/cache" CUDA_CACHE_PATH="$out/cache"
if [[ ! -s "$out/detections.json" ]]; then
    "$sapiens_python" -Bu "$run/detect.py" "$out" > "$out/execution/detect.log" 2>&1
fi
export CUDA_VISIBLE_DEVICES=''
"$body_python" -Bu "$run/fit_video.py" prepare "$out"
jobs=()
for shard in {0..8}; do
    if [[ -f "$out/body/$shard/selection.json" ]]; then
        continue
    fi
    "$body_python" -Bu "$run/fit_video.py" fit "$out" --shard "$shard" > "$out/execution/body_$shard.log" 2>&1 &
    jobs+=("$!")
done
status=0
for job in "${jobs[@]}"; do
    wait "$job" || status=1
done
if (( status != 0 )); then
    exit "$status"
fi
"$body_python" -Bu "$run/fit_video.py" render "$out"
