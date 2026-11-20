#!/usr/bin/env bash
# Full M8 benchmark campaign (~70 min on a 4-core laptop). Results -> bench/results/, log -> campaign.log
set -euo pipefail; cd "$(dirname "$0")"
export MCPAR_BIN="${MCPAR_BIN:-$(cd .. && pwd)/build-native/cli/mcpricer}"
./env_capture.sh
python3 harness.py serial --n 2e8 --reps 5
python3 harness.py strong --n 1e9 --reps 5
python3 harness.py weak   --n0 2.5e8 --reps 5
python3 harness.py hybrid --n 1e9 --reps 5
python3 harness.py chunk  --n 2e8 --reps 5
python3 harness.py vr     --seeds 30
python3 harness.py repro  --n 1e8
python3 harness.py var    --seeds 10
python3 analyze.py
echo CAMPAIGN_DONE
