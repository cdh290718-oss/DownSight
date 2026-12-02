#!/usr/bin/env bash
set -eu
r=runss/2026-12-02_v003_shoulder_repair
o="$PWD/outputs/v003_shoulder_repair"
mkdir -p "$o" "$r/assets" "$r/evidence"
py=$(python -c "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export XDG_CACHE_HOME="$o" MPLCONFIGDIR="$o" NUMBA_CACHE_DIR="$o"
exec "$py" -Bu "$r/repair.py" "$@"
