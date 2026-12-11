#!/usr/bin/env bash
set -euo pipefail
root="$PWD"
out="$root/outputs/robomocap_dv7_fullbody_regeneration_20261211"
mkdir -p "$out"/{tmp,cache}
body_python=$(python -Bc 'import json; print(json.load(open("configs/pipeline.head01.developer.json"))["paths"]["wilor_python"])')
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"
exec "$body_python" -Bu "$root/runs/2026-12-11_robomocap_dv7_fullbody_regeneration/regenerate.py" "$out" "$@"
