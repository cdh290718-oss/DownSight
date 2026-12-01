#!/usr/bin/env bash
set -eu
run=runs/2026-12-01_video004_shoulder_hinge
out="$PWD/outputs/video004_shoulder_hinge_20261201"
mkdir -p "$out"/{cache,tmp}
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache" NUMBA_CACHE_DIR="$out/cache" TMPDIR="$out/tmp"
py=$(python3 -B -c "import json; print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
entry="$1"
if [ "$entry" = fit ]; then
  entry=fit_arms
fi
exec "$py" -Bu "$run/$entry.py" "${@:2}"
