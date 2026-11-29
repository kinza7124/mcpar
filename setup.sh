#!/usr/bin/env bash
# One-time setup for mcpar on Ubuntu 24.04 (native or WSL2).
#
#   ./setup.sh              apt packages (only the missing ones) + Python venv + build + tests
#   ./setup.sh --latex      also install LaTeX so `make paper` can rebuild the IEEE paper
#
# Everything this script downloads or creates stays inside this folder (it lives on the E: drive):
#   .venv/        Python packages for the MCP server, tests and plots
#   .cache/       pip and apt download caches, temporary build files
#   build/        compiled programs
# Only the apt packages themselves are installed into Ubuntu's system folders.
set -euo pipefail
cd "$(dirname "$0")"
REPO="$(pwd)"
mkdir -p .cache/pip .cache/tmp .cache/apt/partial
export PIP_CACHE_DIR="$REPO/.cache/pip" TMPDIR="$REPO/.cache/tmp"

# --- 1. System packages (compiler, CMake, Open MPI, JSON and test libraries) -------------------
PKGS=(build-essential cmake openmpi-bin libopenmpi-dev nlohmann-json3-dev catch2 python3-venv python3-pip)
if [ "${1:-}" = "--latex" ]; then
  PKGS+=(texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-publishers
         texlive-fonts-recommended texlive-pictures texlive-science)
fi
MISSING=()
for p in "${PKGS[@]}"; do dpkg -s "$p" >/dev/null 2>&1 || MISSING+=("$p"); done
if [ ${#MISSING[@]} -gt 0 ]; then
  echo ">> installing: ${MISSING[*]}  (downloads cached in .cache/apt)"
  sudo apt-get update
  sudo apt-get install -y -o Dir::Cache::Archives="$REPO/.cache/apt" "${MISSING[@]}"
else
  echo ">> system packages already installed"
fi

# --- 2. Python virtual environment in .venv/ -------------------------------------------------
# On a Windows drive (/mnt/e) WSL cannot create symlinks, so the venv is made with --copies and
# its lib64 folder is created up front as a real directory instead of a symlink.
if [ ! -x .venv/bin/python ]; then
  echo ">> creating Python venv in .venv/"
  mkdir -p .venv/lib64
  python3 -m venv --copies .venv
fi
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
echo ">> Python packages: $(.venv/bin/python -m pip list 2>/dev/null | grep -icE '^(mcp|pytest|anyio|numpy|scipy|matplotlib) ') of 6 installed"

# --- 3. Build and test -----------------------------------------------------------------------
make build
make test
make test-mcp
echo
echo "Setup done. Try:  make demo      (price an option, check reproducibility across ranks x threads)"
echo "                  make mcp-demo  (drive the engine through the MCP server)"
