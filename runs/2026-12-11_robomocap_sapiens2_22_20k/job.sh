#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
run="$root/runs/2026-12-11_robomocap_sapiens2_22_20k"
trainer="$root/runs/2026-12-10_robomocap_sapiens2_22_training"
plan="$run/evidence/acquisition_plan.json"
out=$(realpath -m "${1:?provide an output directory under outputs/}")
case "$out" in
    "$root/outputs/"*) ;;
    *) exit 2 ;;
esac
test "$(sha256sum "$plan" | cut -d ' ' -f 1)" = 7bcfbd0b1ceb8bcf9533fffbda970ee96524fa1605d5891a2b63aa8727bda9ca
mkdir -p "$out/tmp" "$out/cache"
exec 9>"$out/job.lock"
flock -n 9
trap 'result=$?; printf "%s\n" "$result" > "$out/job.exit"' EXIT
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache"
printf '%s\n' 'Waiting for verified downloads'
(
    flock 8
    if [[ ! -f "$out/download.json" ]]; then
        python -Bu "$trainer/download.py" "$out" --plan "$plan"
    fi
) 8>"$out/download.lock"
if [[ ! -f "$out/preparation.json" ]]; then
    printf '%s\n' 'Preparing the 20000-image training split'
    body_python=$(python -Bc 'import json; print(json.load(open("outputs/initialization_ablation_20261109/model_paths.json"))["body_python"])')
    CUDA_VISIBLE_DEVICES='' "$body_python" -Bu "$run/prepare.py" "$out"
fi
if [[ ! -f "$out/training.json" ]]; then
    printf '%s\n' 'Starting five training epochs and final RMSE test'
    bash "$trainer/run.sh" train "$out" --train-images 20000
fi
