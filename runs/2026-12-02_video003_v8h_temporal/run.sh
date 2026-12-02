#!/usr/bin/env bash
set -eu
r="$PWD/runs/2026-12-02_video003_v8h_temporal"
o="$PWD/outputs/video003_v8h_temporal"
mkdir -p "$o"/{cache,tmp,frames}
export TMPDIR="$o/tmp" XDG_CACHE_HOME="$o/cache" MPLCONFIGDIR="$o/cache" NUMBA_CACHE_DIR="$o/cache"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
py=$(python -Bc "import json; print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
"$py" -Bu "$r/smooth.py"
python -Bu "$r/encode.py"
