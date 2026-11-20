#!/usr/bin/env bash
# RQ1: every factorisation P x T = p for p in {4, 8}. Args pass through (e.g. --n 1e9 --reps 5).
set -euo pipefail; cd "$(dirname "$0")"
./env_capture.sh && python3 harness.py hybrid "$@"
