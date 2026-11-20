#!/usr/bin/env bash
# RQ3: deterministic hash matrix, fast-mode deviation, mt19937 baseline, stream-independence tests.
# Uses the -O2 build (build/), never -march=native.
set -euo pipefail; cd "$(dirname "$0")"
PY="${PY:-$HOME/.venvs/mcpar/bin/python}"; [ -x "$PY" ] || PY=python3
"$PY" harness.py repro --n "${1:-100000000}"
