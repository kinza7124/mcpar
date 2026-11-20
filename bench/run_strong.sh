#!/usr/bin/env bash
# Strong scaling: fixed N, p in {1,2,4,8}; pure-MPI, pure-OpenMP and hybrid splits. Args pass through.
set -euo pipefail; cd "$(dirname "$0")"
./env_capture.sh && python3 harness.py strong "$@"
