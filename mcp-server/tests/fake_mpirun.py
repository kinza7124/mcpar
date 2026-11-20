#!/usr/bin/env python3
"""Fake mpirun: logs its argv (FAKE_MPIRUN_LOG) and execs the program after '-np N'."""
import json
import os
import sys

a = sys.argv[1:]
assert a[0] == "-np", a
if os.environ.get("FAKE_MPIRUN_LOG"):
    with open(os.environ["FAKE_MPIRUN_LOG"], "a") as f:
        f.write(json.dumps(a) + "\n")
prog = a[2:]
if prog[0].endswith(".py"):
    os.execv(sys.executable, [sys.executable, *prog])
os.execv(prog[0], prog)
