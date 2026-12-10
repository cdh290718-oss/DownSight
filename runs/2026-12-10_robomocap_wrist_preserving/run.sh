#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
run="$root/runs/2026-12-10_robomocap_wrist_preserving"
out=$(realpath -m "${1:?give a new output directory under outputs/}")
shift
case "$out" in
    "$root/outputs/"*) ;;
    *) exit 2 ;;
esac
mkdir "$out"
mkdir "$out/tmp" "$out/cache"
py=$(python -Bc 'import json; print(json.load(open("outputs/initialization_ablation_20261109/model_paths.json"))["body_python"])')
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache"
exec "$py" -Bu "$run/experiment.py" "$out" "$@"
