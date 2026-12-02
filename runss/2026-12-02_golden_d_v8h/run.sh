#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
r=runss/2026-12-02_golden_d_v8h
python3 -B "$r/check.py"
if [[ "$#" == 1 && "$1" == check ]]; then exit 0; fi
if [[ "$#" != 2 || "$1" != replay || ! "$2" =~ ^00[34]$ ]]; then
    echo "Usage: bash $r/run.sh check | replay {003|004}" >&2
    exit 2
fi
out="$root/outputs/golden_d_v8h_replay"
mkdir -p "$out"/{cache,tmp}
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache" MPLCONFIGDIR="$out/cache" TMPDIR="$out/tmp"
py=$(python3 -Bc "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
exec "$py" -Bu "$r/replay.py" "$2"
