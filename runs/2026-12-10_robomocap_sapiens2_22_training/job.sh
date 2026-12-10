#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
run="$root/runs/2026-12-10_robomocap_sapiens2_22_training/run.sh"
out=$(realpath -m "${1:?an output directory is required}")
bootstrap_pid=${2:-}
case "$out" in
    "$root/outputs/"*) ;;
    *) exit 2 ;;
esac
(
    set -euo pipefail
    flock -n 9
    trap 'code=$?; printf "%s\n" "$code" > "$out/job.exit"' EXIT
    if [[ -n "$bootstrap_pid" ]]; then
        while [[ ! -f "$out/preparation.json" ]] && kill -0 "$bootstrap_pid" 2>/dev/null; do
            sleep 10
        done
    fi
    if [[ ! -f "$out/download.json" ]]; then
        bash "$run" download "$out"
    fi
    if [[ ! -f "$out/preparation.json" ]]; then
        bash "$run" prepare "$out"
    fi
    bash "$run" train "$out"
) 9>"$out/job.lock"
