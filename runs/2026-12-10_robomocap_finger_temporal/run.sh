#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
run="$root/runs/2026-12-10_robomocap_finger_temporal"
out=$(realpath -m "${1:?give a new output directory under outputs/}")
shift
case "$out" in
    "$root/outputs/"*) ;;
    *) exit 2 ;;
esac
mkdir "$out"
mkdir "$out/tmp" "$out/cache"
py=$(python -Bc 'import json; print(json.load(open("outputs/initialization_ablation_20261109/model_paths.json"))["body_python"])')
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"
exec "$py" -Bu "$run/experiment.py" "$out" "$@"
