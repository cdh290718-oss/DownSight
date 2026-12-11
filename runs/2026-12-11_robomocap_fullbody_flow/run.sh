#!/usr/bin/env bash
set -euo pipefail
root="$PWD"
run="$root/runs/2026-12-11_robomocap_fullbody_flow"
out=$(realpath -m "${1:?give an output directory under outputs/}")
shift
case "$out" in
    "$root/outputs/"*) ;;
    *) exit 2 ;;
esac
mkdir -p "$out"/{tmp,cache}
py=$(python -Bc 'import json; print(json.load(open("configs/pipeline.head01.developer.json"))["paths"]["wilor_python"])')
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache"
if [[ "${1:-}" != clip ]]; then
    "$py" -Bu "$run/train.py" "$out" "$@"
fi
CUDA_VISIBLE_DEVICES='' "$py" -Bu "$run/clip.py" "$out"
