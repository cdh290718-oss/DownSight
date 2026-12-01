#!/usr/bin/env bash
set -eu
run=runs/2026-12-01_video004_arm_cause
name=${DOWNSIGHT_ARM_AUDIT_RUN:-video004_arm_cause_20261201}
case "$name" in
  *[!A-Za-z0-9_-]*) exit 2 ;;
esac
case "${1:-}" in
  sample|detect|diagnose|skin_dq|temporal) ;;
  *) exit 2 ;;
esac
out="$PWD/outputs/$name"
mkdir -p "$out"/{cache,tmp,images,results/assets,results/evidence}
export DOWNSIGHT_ARM_AUDIT_OUT="$out"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache" NUMBA_CACHE_DIR="$out/cache" TMPDIR="$out/tmp"
env_key=body_python
if [ "$1" = detect ]; then
  env_key=pose_python
else
  export CUDA_VISIBLE_DEVICES=''
fi
py=$(python3 -B -c "import sys,json; print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))[sys.argv[1]])" "$env_key")
exec "$py" -Bu "$run/$1.py"
