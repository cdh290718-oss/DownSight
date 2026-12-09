#!/usr/bin/env bash
set -eu
r=runs/2026-12-09_robomocap_v10h_twist_balance
out="$PWD/outputs/robomocap_v10h_twist_balance_20261209"
mkdir -p "$out"/{cache,tmp}
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache" CUDA_VISIBLE_DEVICES=''
body_python=$(python -Bc "import json;print(json.load(open('configs/pipeline.head01.developer.json'))['paths']['body_python'])")
case "${1:-repair}" in
  repair) exec "$body_python" -Bu "$r/repair.py" ;;
  probe) exec "$body_python" -Bu "$r/probe.py" ;;
  *) exit 2 ;;
esac
