#!/usr/bin/env bash
set -eu
r=runss/2026-12-03_v9h_cpu
o="$PWD/outputs/v9h_cpu_20261203"
mkdir -p "$o/cache"
py=$(python -c "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="$o/cache" XDG_CACHE_HOME="$o/cache" NUMBA_CACHE_DIR="$o/cache"
exec "$py" -Bu "$r/rw.py" "$@"
