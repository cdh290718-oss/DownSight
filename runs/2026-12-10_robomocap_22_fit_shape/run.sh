#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
run="$root/runs/2026-12-10_robomocap_22_fit_shape"
out=$(realpath -m "${1:-$root/outputs/robomocap_22_fit_shape_20261210}")
mkdir "$out"
mkdir -p "$out"/{tmp,cache,execution,evidence,hands,body}
py=$(python -Bc "import json; print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"

"$py" -Bu "$run/shape.py" "$out" > "$out/execution/shape.log" 2>&1
echo 0 > "$out/execution/shape.rc"
python3 -Bu "$run/supervise.py" "$out"
"$py" -Bu "$run/body_stage.py" "$out"
"$py" -Bu "$run/verify.py" "$out"
