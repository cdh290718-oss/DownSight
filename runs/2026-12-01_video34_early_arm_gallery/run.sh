#!/usr/bin/env bash
set -eu
run=runs/2026-12-01_video34_early_arm_gallery
clip="${1:-}"
case "$clip" in
  003|004) ;;
  *) exit 2 ;;
esac
stage="${2:-}"
case "$stage" in
  early_init|measure_early_arm|forearm|gallery) ;;
  *) exit 2 ;;
esac
out="$PWD/outputs/video34_early_arm_gallery/$clip"
mkdir -p "$out"/{cache,tmp}
export DOWNSIGHT_ARM_CLIP="$clip"
export PYTHONPATH="$PWD:$PWD/$run" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache" NUMBA_CACHE_DIR="$out/cache" TMPDIR="$out/tmp"
py=$(python3 -B -c "import json; print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
exec "$py" -Bu "$run/$stage.py" "${@:3}"
