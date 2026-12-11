#!/usr/bin/env bash
set -euo pipefail
run=runs/2026-12-11_robomocap_flow_frame_inpaint
out="$PWD/outputs/robomocap_flow_frame_inpaint_continuity_20261211"
mkdir -p "$out"/{tmp,cache}
python_body=$(python -Bc 'import json; print(json.load(open("configs/pipeline.head01.developer.json"))["paths"]["wilor_python"])')
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"
exec "$python_body" -Bu "$run/inpaint.py"
