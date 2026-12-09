#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
run="$root/runs/2026-12-09_robomocap_v10h_official22_full"
out=$(realpath -m "${1:-$root/outputs/robomocap_v10h_official22_full_20261209}")
mkdir "$out"
mkdir -p "$out"/{cache,tmp,execution,evidence,hands}
for name in run_v10h.py score_window.py prepare_window.py; do
    git show "15dfcb9:runs/2026-12-08_robomocap_10h_3s/$name" > "$out/$name"
done
exec python3 -Bu "$run/supervise.py" "$out"
