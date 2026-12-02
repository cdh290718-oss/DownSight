#!/usr/bin/env bash
# Resume completed fits and renders from this run's local output directory.
set -eu
r=runs/2026-12-02_video003_v8h_5s
o=outputs/video003_v8h_5s
mkdir -p "$o"
exec 9>"$o/run.lock"
flock -n 9
if [ ! -f "$o/all/evidence/frames.json" ]; then
    bash "$r/job.sh" frames
fi
if [ ! -f "$o/detect.status" ] || [ "$(cat "$o/detect.status")" != 0 ]; then
    bash "$r/job.sh" detect > "$o/detect.log" 2>&1
    echo 0 > "$o/detect.status"
fi
if [ ! -f "$r/evidence/encoded.json" ] || [ ! -f "$o/video003_v8h_first5s.mp4" ]; then
    python -Bu "$r/sequence.py"
fi
python -B "$r/verify.py"
