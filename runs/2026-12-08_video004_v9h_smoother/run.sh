#!/usr/bin/env bash
set -eu
r="$PWD/runs/2026-12-08_video004_v9h_smoother"
o="$PWD/outputs/video004_v9h_smoother"
mkdir -p "$o"/{cache,tmp}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR="$o/tmp" MPLCONFIGDIR="$o/cache" NUMBA_CACHE_DIR="$o/cache" XDG_CACHE_HOME="$o/cache"
step=$1
case "$step" in
  extract|detect|raw|render|audit)
    bash "$r/job.sh" "$step" > "$o/$step.log" 2>&1
    ;;
  fit)
    python -Bu "$r/sequence.py" >> "$o/fit.log" 2>&1
    ;;
  all)
    if [ ! -s "$o/source.json" ]; then bash "$r/run.sh" extract; fi
    if [ ! -s "$o/original.json" ]; then bash "$r/run.sh" raw & original=$!; fi
    if [ ! -s "$o/all/evidence/detection.json" ]; then bash "$r/run.sh" detect; fi
    bash "$r/run.sh" fit
    if [ -n "${original:-}" ]; then wait "$original"; fi
    bash "$r/run.sh" render
    bash "$r/run.sh" audit
    ;;
  *) exit 2 ;;
esac
