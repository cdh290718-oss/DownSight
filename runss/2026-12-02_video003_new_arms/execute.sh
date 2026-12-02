#!/usr/bin/env bash
set -eu
r=runss/2026-12-02_video003_new_arms
o=outputs/video003_new_arms
mkdir -p "$o"
run() {
  local stage=$1
  shift
  local name="$stage${1:+_$1}"
  local code=0
  bash "$r/run.sh" "$stage" "$@" > "$o/$name.log" 2>&1 || code=$?
  echo "$code" > "$o/$name.status"
  if [ "$code" -ne 0 ]; then tail -20 "$o/$name.log"; return "$code"; fi
}
for step in sample detect prepare fit select; do run "$step"; done
(run seed && run hands) &
hand_pid=$!
run early && run measure
wait "$hand_pid"
(for index in 0 1 2 3; do run control "$index"; done) &
control_pid=$!
for index in 0 1 2 3; do run hinge "$index"; done
wait "$control_pid"
run render
run diagnose
run inspect_starts
run rejected_example
