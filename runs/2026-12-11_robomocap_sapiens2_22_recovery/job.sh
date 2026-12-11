#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
out=$(realpath -m "${1:?provide an output folder under outputs/}")
case "$out" in
    "$root/outputs/"*) ;;
    *) exit 2 ;;
esac
mkdir -p "$out/tmp" "$out/cache"
trap 'code=$?; printf "%s\n" "$code" > "$out/job.exit"' EXIT
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache"
if [[ ! -f "$out/preparation.json" ]]; then
    body_python=$(python -Bc 'import json; print(json.load(open("outputs/initialization_ablation_20261109/model_paths.json"))["body_python"])')
    CUDA_VISIBLE_DEVICES='' "$body_python" -Bu runs/2026-12-11_robomocap_sapiens2_22_recovery/recover.py "$out"
fi
bash runs/2026-12-10_robomocap_sapiens2_22_training/run.sh train "$out"
