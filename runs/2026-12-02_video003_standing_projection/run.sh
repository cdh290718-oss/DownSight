#!/usr/bin/env bash
set -eu
r="$PWD/runs/2026-12-02_video003_standing_projection"
o="$PWD/outputs/video003_standing_projection"
mkdir -p "$o"/{cache,tmp,raw,mesh}
export TMPDIR="$o/tmp" XDG_CACHE_HOME="$o/cache" MPLCONFIGDIR="$o/cache" NUMBA_CACHE_DIR="$o/cache"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
py=$(python -Bc "import json; print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
"$py" -Bu "$r/project_clip.py"
python -Bu "$r/verify.py"
