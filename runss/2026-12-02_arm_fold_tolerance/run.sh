#!/usr/bin/env bash
set -eu
clip=${1:?use 003 or 004}
case "$clip" in 003|004) ;; *) exit 2 ;; esac
r="$PWD/runss/2026-12-02_arm_fold_tolerance"
o="$PWD/outputs/arm_fold_tolerance"
mkdir -p "$o"/{cache,tmp,"$clip"} "$r"/{evidence,assets}
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$o/tmp" XDG_CACHE_HOME="$o/cache" NUMBA_CACHE_DIR="$o/cache" MPLCONFIGDIR="$o/cache"
py=$(python -Bc "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
if [ "${2:-}" = "three" ]; then exec "$py" -Bu "$r/compare_three.py" "$clip"; fi
exec "$py" -Bu "$r/select_arms.py" "$clip"
