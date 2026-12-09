#!/usr/bin/env bash
set -euo pipefail
run=runs/2026-12-09_robomocap_wrist_convention_check
out="$PWD/outputs/robomocap_wrist_convention_check_20261209"
mkdir -p "$out"/{input,tmp,cache}
revision=9f8bd3fef17c236fd6521e47dd7ba909d76bbe9d
dataset="https://huggingface.co/datasets/BitRobot/robomocap/resolve/$revision/actions/dynamic_recovery/DR03/session_007"
for item in meta.json motions/smplx.npz motions/hands_mano.npz; do
    destination="$out/input/${item##*/}"
    if [[ ! -f "$destination" ]]; then
        curl -fsSL --retry 2 "$dataset/$item" -o "$destination.partial"
        mv "$destination.partial" "$destination"
    fi
done
body_python=$(python -Bc 'import json; print(json.load(open("configs/pipeline.head01.developer.json"))["paths"]["body_python"])')
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" NUMBA_CACHE_DIR="$out/cache"
exec "$body_python" -Bu "$run/check.py" "$@"
