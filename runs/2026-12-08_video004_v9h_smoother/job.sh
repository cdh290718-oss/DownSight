#!/usr/bin/env bash
set -eu
r="$PWD/runs/2026-12-08_video004_v9h_smoother"
o="$PWD/outputs/video004_v9h_smoother"
out="$o/${V8H_BATCH:-all}"
mkdir -p "$out"/{evidence,tmp,cache,fit/0,hands,poses}
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" TORCH_HOME="$out/cache" NUMBA_CACHE_DIR="$o/cache" MPLCONFIGDIR="$out/cache" YOLO_CONFIG_DIR="$out/cache" CUDA_CACHE_PATH="$out/cache"
job=$1
case "$job" in
  extract) exec python -Bu "$r/extract.py" ;;
  detect) key=pose_python ;;
  hands)
    repo=$(python -Bc "import json;print(json.load(open('configs/pipeline.head01.developer.json'))['paths']['wilor_repo'])")
    py=$(python -Bc "import json;print(json.load(open('configs/pipeline.head01.developer.json'))['paths']['wilor_python'])")
    test -e "$out/mano_data" || ln -s "$repo/mano_data" "$out/mano_data"
    export PYTHONPATH="$PWD:$repo"
    cd "$out"
    exec "$py" -Bu "$r/job.py" "$job"
    ;;
  *) key=body_python; export CUDA_VISIBLE_DEVICES='' ;;
esac
py=$(python -Bc "import json,sys;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))[sys.argv[1]])" "$key")
case "$job" in
  raw|render|audit) exec "$py" -Bu "$r/presentation.py" "$job" ;;
  *) exec "$py" -Bu "$r/job.py" "$job" ;;
esac
