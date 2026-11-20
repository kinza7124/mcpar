#!/usr/bin/env bash
# Weak scaling: N = N0 * p (constant work per core). Args pass through (e.g. --n0 2.5e8).
set -euo pipefail; cd "$(dirname "$0")"
./env_capture.sh && python3 harness.py weak "$@"
