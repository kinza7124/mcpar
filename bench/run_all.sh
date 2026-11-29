#!/usr/bin/env bash
# Full benchmark campaign (~70 min on a 4-core laptop). Results -> bench/results/.
# Needs the benchmark build first: `make native`.
# If a run is interrupted, start it again with MCPAR_RESUME=1: finished configurations are skipped.
set -euo pipefail; cd "$(dirname "$0")"
PY="${PY:-../.venv/bin/python}"; [ -x "$PY" ] || PY=python3
export MCPAR_BIN="${MCPAR_BIN:-$(cd .. && pwd)/build-native/cli/mcpricer}"
[ "${MCPAR_RESUME:-0}" = 1 ] || ./env_capture.sh
"$PY" harness.py serial --n 2e8 --reps 5       # plain serial loop (baseline for speedup)
"$PY" harness.py strong --n 1e9 --reps 5       # strong scaling
"$PY" harness.py weak   --n0 2.5e8 --reps 5    # weak scaling
"$PY" harness.py hybrid --n 1e9 --reps 5       # RQ1: ranks x threads split
"$PY" harness.py chunk  --n 2e8 --reps 5       # chunk-size sweep
"$PY" harness.py vr     --seeds 30             # RQ2: variance reduction
"$PY" harness.py repro  --n 1e8                # RQ3: reproducibility
"$PY" harness.py var    --seeds 10             # RQ4: distributed VaR
"$PY" analyze.py
"$PY" logic_checks.py
echo CAMPAIGN_DONE
