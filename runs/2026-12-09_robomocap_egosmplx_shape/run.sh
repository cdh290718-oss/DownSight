#!/usr/bin/env bash
set -eu
r=runs/2026-12-09_robomocap_egosmplx_shape
out="$PWD/outputs/robomocap_egosmplx_shape_20261209"
mkdir -p "$out"/{cache,tmp}
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache" TORCH_HOME="$out/cache" CUDA_CACHE_PATH="$out/cache"
body_python=$(python -Bc "import json;print(json.load(open('configs/pipeline.head01.developer.json'))['paths']['body_python'])")
if [ ! -s "$out/betas.json" ]; then python -Bu "$r/predict.py"; fi
CUDA_VISIBLE_DEVICES='' "$body_python" -Bu "$r/render.py"
