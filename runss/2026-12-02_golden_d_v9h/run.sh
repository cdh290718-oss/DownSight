#!/usr/bin/env bash
set -eu
r=runss/2026-12-02_golden_d_v9h
case "${1:-}" in
 check) shift; exec python -B "$r/check.py" "$@" ;;
 rw100) shift; python -B "$r/check.py"; exec python -B runss/2026-12-03_v9h_cpu/batch.py "$@" ;;
 replay) shift ;;
 *) echo "Usage: run.sh check | replay FRAME | rw100 NEW_OUTPUT_DIRECTORY" >&2; exit 2 ;;
esac
python -B "$r/check.py"
o="$PWD/outputs/golden_d_v9h"
mkdir -p "$o"
py=$(python -c "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$o" XDG_CACHE_HOME="$o" NUMBA_CACHE_DIR="$o"
exec "$py" -Bu "$r/replay.py" "$@"
