#!/usr/bin/env bash
set -eu
r="$PWD/runss/2026-12-02_video003_new_arms"
out="$PWD/outputs/video003_new_arms"
mkdir -p "$out"/{images,fit/0,runtime,tmp,hands,assets,export}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" TORCH_HOME="$out/runtime" XDG_CACHE_HOME="$out/runtime" NUMBA_CACHE_DIR="$out/runtime" MPLCONFIGDIR="$out/runtime" YOLO_CONFIG_DIR="$out/runtime" CUDA_CACHE_PATH="$out/runtime"
job=$1
shift
key=body_python
case "$job" in
 detect) key=pose_python ;;
 hands) repo=$(python -Bc "import json;print(json.load(open('configs/pipeline.head01.developer.json'))['paths']['wilor_repo'])")
        py=$(python -Bc "import json;print(json.load(open('configs/pipeline.head01.developer.json'))['paths']['wilor_python'])")
        test -e "$out/mano_data" || ln -s "$repo/mano_data" "$out/mano_data"
        export PYTHONPATH="$PWD:$repo"
        cd "$out"
        exec "$py" -Bu "$r/dispatch.py" hands ;;
 *) export CUDA_VISIBLE_DEVICES='' ;;
esac
py=$(python -Bc "import json,sys;print(json.load(open('outputs/initialization_ablation_20261109/model_paths.json'))[sys.argv[1]])" "$key")
case "$job" in
 rejected_example) exec "$py" -Bu "$r/rejected_example.py" ;;
 inspect_starts) exec "$py" -Bu "$r/inspect_starts.py" ;;
 diagnose) exec "$py" -Bu "$r/dispatch.py" diagnose ;;
 sample) exec "$py" -Bu "$r/sample.py" ;;
 detect) exec "$py" -Bu -c "import sys;sys.path.insert(0,sys.argv[1]);from paths_local import OUT,RUN;import detect;detect.OUT,detect.RUN=OUT,RUN;detect.main()" "$r" ;;
 prepare|fit|select|seed) exec "$py" -Bu "$r/dispatch.py" "$job" ;;
 *) exec "$py" -Bu "$r/dispatch.py" "$job" "$@" ;;
esac
