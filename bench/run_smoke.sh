#!/usr/bin/env bash
# Benchmark smoke test (< 2 minutes): tiny strong-scaling + hybrid grid into bench/results/smoke/.
set -euo pipefail; cd "$(dirname "$0")"
PY="${PY:-../.venv/bin/python}"; [ -x "$PY" ] || PY=python3
export MCPAR_BIN="${MCPAR_BIN:-$(cd .. && pwd)/build/cli/mcpricer}"
MCPAR_RESULTS="$(pwd)/results/smoke" ./env_capture.sh
"$PY" harness.py smoke
"$PY" analyze.py --results results/smoke
