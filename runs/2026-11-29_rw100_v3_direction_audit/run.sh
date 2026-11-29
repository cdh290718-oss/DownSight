#!/usr/bin/env bash
set -eu
run=runs/2026-11-29_rw100_v3_direction_audit
out="$PWD/outputs/rw100_v3_direction_audit_20261129"
mkdir -p "$out"/{cache,tmp}
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache" NUMBA_CACHE_DIR="$out/cache" TMPDIR="$out/tmp"
py=$(python3 -B -c "import json; print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
exec "$py" -Bu "$run/$1.py" "${@:2}"
