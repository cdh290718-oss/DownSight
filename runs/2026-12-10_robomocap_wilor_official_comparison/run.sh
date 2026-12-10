#!/usr/bin/env bash
set -euo pipefail
run=runs/2026-12-10_robomocap_wilor_official_comparison
out="$PWD/outputs/robomocap_wilor_official_comparison_20261210"
mkdir -p "$out"/{tmp,cache}
body_python=$(python -Bc 'import json; print(json.load(open("configs/pipeline.head01.developer.json"))["paths"]["body_python"])')
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache"
exec "$body_python" -Bu "$run/compare.py"
