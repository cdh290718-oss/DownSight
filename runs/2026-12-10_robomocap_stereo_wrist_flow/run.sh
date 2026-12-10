#!/usr/bin/env bash
set -euo pipefail
root="$PWD"
run="$root/runs/2026-12-10_robomocap_stereo_wrist_flow"
out="$root/outputs/robomocap_stereo_wrist_flow_20261210"
mkdir -p "$out"/{tmp,cache}
test -e "$out/mano_data" || ln -s "$root/../WiLoR/mano_data" "$out/mano_data"
setting() {
    python -Bc 'import json,sys; print(json.load(open("configs/pipeline.head01.developer.json"))["paths"][sys.argv[1]])' "$1"
}
body_python=$(setting body_python)
wilor_python=$(setting wilor_python)
wilor_repo=$(setting wilor_repo)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache"
if [[ ! -f "$out/observations.json" ]]; then
    (cd "$out" && PYTHONPATH="$root:$wilor_repo" "$wilor_python" -Bu "$run/observe.py")
fi
if [[ "${1:-}" != observe ]]; then
    CUDA_VISIBLE_DEVICES='' PYTHONPATH="$root" "$body_python" -Bu "$run/repair.py"
fi
