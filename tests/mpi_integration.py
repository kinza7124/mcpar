#!/usr/bin/env python3
"""MPI integration tests for mcpricer (spec M3 / section 13). Stdlib only.

usage: mpi_integration.py <path-to-mcpricer> [mpirun]
"""
import json
import os
import subprocess
import sys
import tempfile

BIN = sys.argv[1]
MPIRUN = sys.argv[2] if len(sys.argv) > 2 else "mpirun"
FAILS = []


def run(cfg, ranks=1, threads=1, singleton=False, extra=(), raw=None, timeout=300):
    stdin = raw if raw is not None else json.dumps(cfg)
    cmd = [BIN, "--config", "-", "--threads", str(threads), "-q", *extra]
    if not singleton:
        cmd = [MPIRUN, "-np", str(ranks), "--bind-to", "none", "--oversubscribe", *cmd]
    p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
    return p


def result(cfg, **kw):
    p = run(cfg, **kw)
    if p.returncode != 0:
        raise AssertionError(f"exit {p.returncode}: {p.stdout} {p.stderr}")
    return json.loads(p.stdout)


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -- {detail}"))
    if not cond:
        FAILS.append(name)


def price(paths, seed=42, vr=("antithetic", "control_variate"), det=True, chunk=65536, rng="philox", option=None):
    return {
        "task": "price",
        "model": {"type": "gbm", "s0": 100.0, "r": 0.05, "sigma": 0.2, "T": 1.0},
        "option": option or {"type": "european", "style": "call", "strike": 100.0},
        "sim": {"paths": paths, "seed": seed, "chunk_size": chunk, "rng": rng,
                "variance_reduction": list(vr), "deterministic": det},
        "output": {"convergence_points": 8},
    }


CONFIGS = [(1, 1), (2, 1), (1, 4), (2, 2), (4, 2)]

# 1. Deterministic reproducibility matrix (N not divisible by P or by the chunk size).
for label, cfg in [
    ("european", price(3_000_001, chunk=65536)),
    ("asian", price(400_003, vr=("control_variate",), chunk=10_000,
                    option={"type": "asian", "style": "call", "strike": 100.0, "steps": 12})),
]:
    hashes = {}
    for P, T in CONFIGS:
        hashes[(P, T)] = result(cfg, ranks=P, threads=T)["reproducibility"]["result_hash"]
    check(f"deterministic {label}: identical result_hash for {CONFIGS}", len(set(hashes.values())) == 1, hashes)

var_cfg = {"task": "var", "sim": {"paths": 1_000_003, "seed": 5, "chunk_size": 30_000, "deterministic": True},
           "var": {"assets": [{"s0": 150, "mu": 0.08, "sigma": 0.3}, {"s0": 80, "mu": 0.06, "sigma": 0.22}],
                   "weights": [200, 500], "correlation": [[1, 0.6], [0.6, 1]], "horizon": 0.004, "confidence": 0.99}}
vh = {pt: result(var_cfg, ranks=pt[0], threads=pt[1])["reproducibility"]["result_hash"] for pt in CONFIGS}
check("deterministic var: identical result_hash across configs", len(set(vh.values())) == 1, vh)

# 2. Fast mode agrees with deterministic to 1e-10 relative.
det = result(price(3_000_001), ranks=1, threads=1)
for P, T in [(2, 2), (4, 2)]:
    fast = result(price(3_000_001, det=False), ranks=P, threads=T)
    rel = abs(fast["estimate"] - det["estimate"]) / abs(det["estimate"])
    check(f"fast mode ({P}x{T}) within 1e-10 relative of deterministic (rel={rel:.2e})", rel < 1e-10)

# 3. Tiny N: fewer chunks than ranks; ranks with no work must not hang.
r = result(price(10, vr=()), ranks=4, threads=2)
check("tiny N (1 chunk, 4 ranks) completes", r["status"] == "ok" and r["paths_used"] == 10)
r = result(price(3, vr=(), chunk=1), ranks=4, threads=1)
check("N=3 < ranks=4 with chunk 1 completes", r["paths_used"] == 3)

# 4. Singleton mode (no mpirun) equals mpirun -np 1.
s = result(price(200_000), singleton=True, threads=2)
m = result(price(200_000), ranks=1, threads=2)
check("singleton mode works and matches -np 1", s["reproducibility"]["result_hash"] == m["reproducibility"]["result_hash"])

# 5. Rank-0-only output.
p = run(price(100_000), ranks=4, threads=1)
objs = p.stdout.count('"status"')
check("only rank 0 writes stdout (one JSON object with 4 ranks)", p.returncode == 0 and objs == 1, p.stdout[:200])

# 6. --out file.
with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, "r.json")
    p = run(price(100_000), ranks=2, threads=1, extra=("--out", out))
    check("--out writes the result file", p.returncode == 0 and json.load(open(out))["status"] == "ok")

# 7. Exit codes and JSON errors.
p = run(None, ranks=2, raw="{not json")
check("invalid JSON -> exit 2 with JSON error", p.returncode == 2 and json.loads(p.stdout)["status"] == "error")
bad = price(1000)
bad["model"]["sigma"] = -0.1
p = run(bad, ranks=2)
check("negative volatility -> exit 2", p.returncode == 2 and "volatility" in json.loads(p.stdout)["error"]["message"])
p = subprocess.run([BIN, "--config", "/nonexistent.json", "-q"], capture_output=True, text=True)
check("missing config file -> exit 2", p.returncode == 2)
p = subprocess.run([BIN, "--threads", "zero"], capture_output=True, text=True)
check("bad --threads -> exit 2", p.returncode == 2)

# 8. mt19937 baseline is NOT reproducible across (P, T); Philox is.
mt = {pt: result(price(1_000_000, rng="mt19937", vr=()), ranks=pt[0], threads=pt[1])["estimate"]
      for pt in [(1, 1), (2, 1), (2, 2)]}
check("mt19937 baseline changes with (P,T)", len(set(mt.values())) > 1, mt)

print(f"\n{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
