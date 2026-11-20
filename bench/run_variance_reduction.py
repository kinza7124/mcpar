#!/usr/bin/env python3
"""RQ2: variance reduction sweep. Thin wrapper over harness.py vr (args pass through)."""
import subprocess, sys
from pathlib import Path
sys.exit(subprocess.call([sys.executable, str(Path(__file__).with_name("harness.py")), "vr", *sys.argv[1:]]))
