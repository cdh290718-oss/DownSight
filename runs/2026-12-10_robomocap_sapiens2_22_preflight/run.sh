#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
run="$root/runs/2026-12-10_robomocap_sapiens2_22_preflight"
out=$(realpath -m "${1:?provide a new output directory under outputs/}")
case "$out" in
    "$root/outputs/"*) ;;
    *) exit 2 ;;
esac
mkdir "$out"
mkdir "$out/tmp" "$out/cache"
git show 56ee49398f8f3d528b912200a2ca1fc3dc926a0a:runs/2026-12-10_robomocap_sapiens2_22_plan/evidence/joint_mapping.json > "$out/joint_mapping.json"
body_python=$(python -Bc 'import json; print(json.load(open("outputs/initialization_ablation_20261109/model_paths.json"))["body_python"])')
sapiens_python="$root/../miniconda3/envs/stereo-hand-fusion/bin/python"
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"
export CUDA_CACHE_PATH="$out/cache" TORCH_HOME="$out/cache" HF_HOME="$out/cache"
CUDA_VISIBLE_DEVICES='' "$body_python" -Bu "$run/labels.py" "$out"
exec "$sapiens_python" -Bu "$run/smoke.py" "$out"
