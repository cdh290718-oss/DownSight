#!/usr/bin/env bash
set -eu
r="$PWD/runs/2026-11-30_video004_arm_position_sensitivity"
o="$PWD/outputs/video004_arm_position_sensitivity_20261130"
mkdir -p "$o/runtime"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD" XDG_CACHE_HOME="$o/runtime" MPLCONFIGDIR="$o/runtime" TMPDIR="$o/runtime"
py=$(python3 -B -c "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
exec "$py" -Bu "$r/position.py" "$@"
