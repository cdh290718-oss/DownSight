#!/usr/bin/env bash
set -eu
r="$PWD/runs/2026-12-03_video003_v9h_full"
o="$PWD/outputs/video003_v9h_full"
mkdir -p "$o"/{v9h,v9h_logs,cache,tmp}
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$o/tmp" MPLCONFIGDIR="$o/cache" XDG_CACHE_HOME="$o/cache" NUMBA_CACHE_DIR="$o/cache"
exec python -Bu "$r/v9_batch.py" "$@"
