#!/usr/bin/env bash
set -eu
r=runs/2026-12-09_video004_silhouette_diagnosis
o="$PWD/outputs/video004_silhouette_diagnosis_20261209"
mkdir -p "$o"/{cache,tmp}
py=$(python -Bc "import json; print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$o/tmp" MPLCONFIGDIR="$o/cache" XDG_CACHE_HOME="$o/cache"
"$py" -Bu "$r/audit.py"
"$py" -Bu "$r/detail.py"
