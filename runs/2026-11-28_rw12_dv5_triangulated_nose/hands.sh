#!/usr/bin/env bash
set -eu
root="$PWD"
out="$root/outputs/rw12_dv5_triangulated_nose_20261128"
run="$root/runs/2026-11-28_rw12_dv5_triangulated_nose"
mkdir -p "$out"/{poses,runtime,tmp}
py=$(python3 -B -c "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['wilor_python'])")
wilor=$(python3 -B -c "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['wilor_repo'])")
export PYTHONPATH="$root:$wilor" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$out/runtime" YOLO_CONFIG_DIR="$out/runtime" MPLCONFIGDIR="$out/runtime" TORCH_HOME="$out/runtime" TMPDIR="$out/tmp"
cd "$out"
if [ ! -e mano_data ]; then ln -s "$wilor/mano_data" mano_data; fi
exec "$py" -Bu "$run/hands.py"
