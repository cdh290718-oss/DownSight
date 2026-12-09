#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
run="$root/runs/2026-12-09_robomocap_v10h_official2d"
archive="$root/outputs/robomocap_10h_3s_20261208"
out="${1:-$root/outputs/robomocap_v10h_official2d_20261209}"
out=$(realpath -m "$out")
baseline=aed3225dde787d37b16ae7de7012914c9b5a047d
mkdir "$out"
mkdir -p "$out"/{cache,tmp,execution,evidence,hands}
for name in run_v10h.py score_window.py prepare_window.py; do
    git show "$baseline:runs/2026-12-08_robomocap_10h_3s/$name" > "$out/$name"
done

model_path() {
    python -Bc 'import json,sys; print(json.load(open("outputs/initialization_ablation_20261109/model_paths.json"))[sys.argv[1]])' "$1"
}
body_python=$(model_path body_python)
wilor_python=$(model_path wilor_python)
wilor_root=$(model_path wilor_repo)

export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache"
export NUMBA_CACHE_DIR="$out/cache" TORCH_HOME="$out/cache" YOLO_CONFIG_DIR="$out/cache"
export CUDA_CACHE_PATH="$out/cache" HF_HOME="$out/cache" TRITON_CACHE_DIR="$out/cache"

run_stage() {
    local name=$1 rc=0
    shift
    "$@" > "$out/execution/$name.log" 2>&1 || rc=$?
    echo "$rc" > "$out/execution/$name.rc"
    tail -10 "$out/execution/$name.log"
    return "$rc"
}

run_stage release bash runss/2026-12-03_golden_d_v10h/run.sh check
run_stage projection "$body_python" -Bu "$run/prepare.py" "$root" "$archive" "$out" "$baseline"
run_stage prepare "$body_python" -Bu "$out/run_v10h.py" "$root" "$out" prepare --shard-size 1
run_stage body "$body_python" -Bu "$out/run_v10h.py" "$root" "$out" body --shard 0
run_stage seed "$body_python" -Bu "$out/run_v10h.py" "$root" "$out" seed

ln -s "$wilor_root/mano_data" "$out/mano_data"
(
    cd "$out"
    export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$root:$wilor_root"
    run_stage hands "$wilor_python" -Bu "$out/run_v10h.py" "$root" "$out" hands
) &
hands_job=$!
run_stage early "$body_python" -Bu "$out/run_v10h.py" "$root" "$out" early --shard 0
wait "$hands_job"

run_stage select "$body_python" -Bu "$run/finish.py" "$root" "$archive" "$out" select
run_stage compare "$body_python" -Bu "$out/score_window.py" "$root" "$out"
run_stage render "$body_python" -Bu "$run/finish.py" "$root" "$archive" "$out" render
