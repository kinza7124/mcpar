#!/usr/bin/env bash
# Resume an interrupted campaign: configs that already have >= 5 measured runs in the CSVs are skipped.
# (serial baseline is complete if bench/results/serial/serial.csv has 6 rows and is not re-run.)
set -euo pipefail; cd "$(dirname "$0")"
export MCPAR_BIN="${MCPAR_BIN:-$(cd .. && pwd)/build-native/cli/mcpricer}"
export MCPAR_RESUME=1
[ "$(wc -l < results/serial/serial.csv 2>/dev/null || echo 0)" -ge 7 ] || python3 harness.py serial --n 2e8 --reps 5
python3 harness.py strong --n 1e9 --reps 5
python3 harness.py weak   --n0 2.5e8 --reps 5
python3 harness.py hybrid --n 1e9 --reps 5
python3 harness.py chunk  --n 2e8 --reps 5
python3 harness.py vr     --seeds 30
python3 harness.py repro  --n 1e8
python3 harness.py var    --seeds 10
python3 analyze.py
echo CAMPAIGN_DONE
