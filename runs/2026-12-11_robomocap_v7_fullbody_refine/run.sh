#!/usr/bin/env bash
set -euo pipefail
run=runs/2026-12-11_robomocap_v7_fullbody_refine
out="$PWD/outputs/robomocap_v7_fullbody_refine_geometry_20261211"
mkdir -p "$out"/{tmp,cache}
body_python=$(python -Bc 'import json; print(json.load(open("configs/pipeline.head01.developer.json"))["paths"]["body_python"])')
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"
if [[ "${1:-}" != "skin" ]]; then
    "$body_python" -Bu "$run/refine.py"
fi
"$body_python" -Bu "$run/skin.py"
