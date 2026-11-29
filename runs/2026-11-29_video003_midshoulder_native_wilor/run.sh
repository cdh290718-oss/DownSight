#!/usr/bin/env bash
set -eu
root="$PWD"
run="$root/runs/2026-11-29_video003_midshoulder_native_wilor"
out="$root/outputs/video003_midshoulder_native_wilor_20261129"
mkdir -p "$out"/{fit/0,images,hands,export,runtime/cache,runtime/tmp,runtime/mpl,runtime/cuda,runtime/yolo}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$root" XDG_CACHE_HOME="$out/runtime/cache" TMPDIR="$out/runtime/tmp"
export MPLCONFIGDIR="$out/runtime/mpl" CUDA_CACHE_PATH="$out/runtime/cuda" YOLO_CONFIG_DIR="$out/runtime/yolo"
export TORCH_HOME="$out/runtime/cache" NUMBA_CACHE_DIR="$out/runtime/cache" NUMBA_NUM_THREADS=1
job=$1
if [[ "$job" == hands ]]; then
    config=configs/pipeline.head01.developer.json
    repo=$(python3 -B -c "import json;print(json.load(open('$config'))['paths']['wilor_repo'])")
    py=$(python3 -B -c "import json;print(json.load(open('$config'))['paths']['wilor_python'])")
    [[ -e "$out/mano_data" ]] || ln -s "$repo/mano_data" "$out/mano_data"
    export PYTHONPATH="$root:$repo" CUDA_VISIBLE_DEVICES=0
    cd "$out"
    exec "$py" -Bu "$run/predict_hands.py"
fi
export CUDA_VISIBLE_DEVICES=''
py=$(python3 -B -c "import json;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))['body_python'])")
exec "$py" -Bu "$run/$job.py" "${@:2}"
