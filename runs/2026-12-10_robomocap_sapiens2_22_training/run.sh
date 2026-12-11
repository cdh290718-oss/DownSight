#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
run="$root/runs/2026-12-10_robomocap_sapiens2_22_training"
out=$(realpath -m "${2:?use an output directory under outputs/}")
case "$out" in
    "$root/outputs/"*) ;;
    *) exit 2 ;;
esac
case "${1:?choose download, prepare, train, or smoke}" in
    download|prepare|train|smoke) ;;
    *) exit 2 ;;
esac
mkdir -p "$out/cache" "$out/tmp"
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"
export CUDA_CACHE_PATH="$out/cache" TORCH_HOME="$out/cache" HF_HOME="$out/cache"
case "$1" in
    download)
        exec python -Bu "$run/download.py" "$out" ;;
    prepare)
        body_python=$(python -Bc 'import json; print(json.load(open("outputs/initialization_ablation_20261109/model_paths.json"))["body_python"])')
        CUDA_VISIBLE_DEVICES='' exec "$body_python" -Bu "$run/prepare.py" "$out" ;;
    train|smoke)
        if [[ ! -f "$out/joint_mapping.json" ]]; then
            git show 56ee49398f8f3d528b912200a2ca1fc3dc926a0a:runs/2026-12-10_robomocap_sapiens2_22_plan/evidence/joint_mapping.json > "$out/joint_mapping.json"
        fi
        sapiens_python="$root/../miniconda3/envs/stereo-hand-fusion/bin/python"
        exec "$sapiens_python" -Bu "$run/train.py" "$out" "$1" "${@:3}" ;;
esac
