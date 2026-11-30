#!/usr/bin/env bash
set -eu
run=runs/2026-11-30_video004_v7_network_spine
out="$PWD/outputs/video004_v7_network_spine_20261130"
mkdir -p "$out"/{cache,tmp}
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache" NUMBA_CACHE_DIR="$out/cache" TMPDIR="$out/tmp" TORCH_HOME="$out/cache/torch"
if [ "$1" != predict ]; then
  export CUDA_VISIBLE_DEVICES=''
fi
py=$(python3 -B -c "import json; print(json.load(open('configs/pipeline.head01.developer.json'))['paths']['body_python'])")
exec "$py" -Bu "$run/$1.py" "${@:2}"
