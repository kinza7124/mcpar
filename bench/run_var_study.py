#!/usr/bin/env python3
"""RQ4: histogram VaR vs exact / analytic quantiles. Thin wrapper over harness.py var (args pass through)."""
import subprocess, sys
from pathlib import Path
sys.exit(subprocess.call([sys.executable, str(Path(__file__).with_name("harness.py")), "var", *sys.argv[1:]]))
