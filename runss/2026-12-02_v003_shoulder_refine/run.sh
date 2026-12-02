#!/usr/bin/env bash
set -eu
r=runss/2026-12-02_v003_shoulder_refine
o="$PWD/outputs/v003_shoulder_refine"
mkdir -p "$o" "$r/evidence" "$r/assets"
py=$(python -c "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$o" XDG_CACHE_HOME="$o" NUMBA_CACHE_DIR="$o"
exec "$py" -Bu "$r/refine.py"
