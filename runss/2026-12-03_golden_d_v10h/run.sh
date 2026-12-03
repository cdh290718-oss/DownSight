#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
exec python -B runss/2026-12-03_golden_d_v10h/entry.py "$@"
