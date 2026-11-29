#!/usr/bin/env bash
set -eu
run=runs/2026-11-29_golden_d_v7
runtime="$PWD/outputs/golden_d_v7_runtime"
mkdir -p "$runtime"/{cache,tmp}
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export XDG_CACHE_HOME="$runtime/cache" MPLCONFIGDIR="$runtime/cache" NUMBA_CACHE_DIR="$runtime/cache" TMPDIR="$runtime/tmp"
py=$(python3 -Bc "import json; print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
exec "$py" -Bu "$run/$1.py" "${@:2}"
