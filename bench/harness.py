#!/usr/bin/env python3
"""Benchmark harness for mcpar (spec section 9). Stdlib only.

Every experiment writes tidy CSV (one row per run) to bench/results/<exp>/<exp>.csv.
Methodology: 1 warm-up run (discarded) + REPS measured runs per configuration, MPI_Wtime-based
timings reported by the engine (max across ranks), binding flags recorded per row.

  harness.py strong  [--n N] [--reps R] [--max-p P]
  harness.py weak    [--n0 N0] [--reps R]
  harness.py hybrid  [--n N] [--reps R]
  harness.py vr      [--seeds S]
  harness.py repro
  harness.py var
  harness.py chunk   [--n N]
  harness.py serial  [--n N]
  harness.py smoke
Environment: MCPAR_BIN (default build-native/cli/mcpricer), MCPAR_RESULTS (default bench/results).
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = os.environ.get("MCPAR_BIN", str(ROOT / "build-native" / "cli" / "mcpricer"))
BIN_REPRO = os.environ.get("MCPAR_BIN_REPRO", str(ROOT / "build" / "cli" / "mcpricer"))
SERIAL = os.environ.get("MCPAR_SERIAL", str(Path(BIN).parent / "mcserial"))
RESULTS = Path(os.environ.get("MCPAR_RESULTS", ROOT / "bench" / "results"))
PHYS_CORES = int(os.environ.get("MCPAR_PHYS_CORES", "4"))
HW_THREADS = os.cpu_count() or PHYS_CORES

COLUMNS = ["exp", "P", "T", "p", "N", "rng", "vr", "det", "rep", "warmup", "wall_s", "simulate_s", "reduce_s",
           "estimate", "std_error", "abs_error", "reference", "seed", "result_hash", "chunk_size", "smt", "bind",
           "comm_bytes", "extra"]


def binding(P, T):
    """mpirun args + env for P ranks x T threads. Uses physical cores when P*T <= cores, else SMT."""
    p = P * T
    env = dict(os.environ, OMP_NUM_THREADS=str(T), OMP_PROC_BIND="close")
    if p <= PHYS_CORES:
        env["OMP_PLACES"] = "cores"
        args = ["--bind-to", "core", "--map-by", f"ppr:{P}:node:PE={T}"]
        smt = False
    else:
        env["OMP_PLACES"] = "threads"
        args = ["--use-hwthread-cpus", "--bind-to", "hwthread", "--map-by", f"ppr:{P}:node:PE={T}"]
        smt = True
    return args, env, smt


def price_cfg(N, seed=42, vr=(), det=False, chunk=65536, rng="philox", conv=0, option=None):
    return {
        "task": "price",
        "model": {"type": "gbm", "s0": 100.0, "r": 0.05, "sigma": 0.2, "T": 1.0},
        "option": option or {"type": "european", "style": "call", "strike": 100.0},
        "sim": {"paths": int(N), "seed": seed, "chunk_size": chunk, "rng": rng,
                "variance_reduction": list(vr), "deterministic": det},
        "output": {"convergence_points": conv},
    }


def run_engine(cfg, P, T, binary=BIN, bind=True, timeout=3600):
    if bind:
        args, env, smt = binding(P, T)
    else:
        args, env, smt = ["--bind-to", "none", "--oversubscribe"], dict(os.environ, OMP_NUM_THREADS=str(T)), False
    cmd = ["mpirun", "-np", str(P), *args, binary, "--config", "-", "--threads", str(T), "-q"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, input=json.dumps(cfg), capture_output=True, text=True, env=env, timeout=timeout)
    outer = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"run failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    r = json.loads(p.stdout)
    r["_outer_s"] = outer
    r["_bind"] = " ".join(args)
    r["_smt"] = smt
    return r


def row(exp, cfg, r, P, T, rep, warmup=False, extra=None):
    sim = cfg["sim"]
    ref = r.get("reference") or {}
    est = r.get("estimate", r.get("var"))
    refval = ref.get("value", ref.get("var"))
    return {
        "exp": exp, "P": P, "T": T, "p": P * T, "N": sim["paths"], "rng": sim.get("rng", "philox"),
        "vr": "+".join(sim.get("variance_reduction", [])) or "none", "det": int(bool(sim.get("deterministic"))),
        "rep": rep, "warmup": int(warmup), "wall_s": r["timing"]["total_s"],
        "simulate_s": r["timing"].get("simulate_s"), "reduce_s": r["timing"].get("reduce_s"),
        "estimate": est, "std_error": r.get("std_error"),
        "abs_error": abs(est - refval) if refval is not None else "", "reference": refval if refval is not None else "",
        "seed": sim["seed"], "result_hash": r["reproducibility"]["result_hash"], "chunk_size": sim.get("chunk_size", 65536),
        "smt": int(r["_smt"]), "bind": r["_bind"], "comm_bytes": r["parallel"].get("comm_bytes", ""),
        "extra": json.dumps(extra or {}),
    }


RESUME = os.environ.get("MCPAR_RESUME", "0") == "1"


class Writer:
    """CSV writer. With MCPAR_RESUME=1 existing rows are kept and completed configs are skipped."""

    def __init__(self, exp, name=None):
        d = RESULTS / exp
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"{name or exp}.csv"
        self.done = {}
        if RESUME and self.path.exists():
            with open(self.path) as f:
                for r in csv.DictReader(f):
                    if r["warmup"] == "0":
                        k = (int(r["P"]), int(r["T"]), int(r["N"]), int(r["chunk_size"]), int(r["det"]))
                        self.done[k] = self.done.get(k, 0) + 1
            self.f = open(self.path, "a", newline="")
            self.w = csv.DictWriter(self.f, fieldnames=COLUMNS)
        else:
            self.f = open(self.path, "w", newline="")
            self.w = csv.DictWriter(self.f, fieldnames=COLUMNS)
            self.w.writeheader()

    def completed(self, cfg, P, T, reps):
        s = cfg["sim"]
        k = (P, T, int(s["paths"]), int(s.get("chunk_size", 65536)), int(bool(s.get("deterministic"))))
        return self.done.get(k, 0) >= reps

    def add(self, r):
        self.w.writerow(r)
        self.f.flush()

    def close(self):
        self.f.close()
        print(f"wrote {self.path}", file=sys.stderr)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def measure(w, exp, cfg, P, T, reps, binary=BIN, extra=None):
    if w.completed(cfg, P, T, reps):
        log(f"{exp} P={P} T={T} N={cfg['sim']['paths']:.3g} already complete (resume) - skipped")
        return
    r = run_engine(cfg, P, T, binary)  # warm-up (recorded but flagged)
    w.add(row(exp, cfg, r, P, T, 0, warmup=True, extra=extra))
    walls = []
    for k in range(1, reps + 1):
        r = run_engine(cfg, P, T, binary)
        w.add(row(exp, cfg, r, P, T, k, extra=extra))
        walls.append(r["timing"]["total_s"])
    log(f"{exp} P={P} T={T} N={cfg['sim']['paths']:.3g} mean={sum(walls)/len(walls):.3f}s min={min(walls):.3f}s")


def cores_list(max_p):
    out, p = [], 1
    while p <= max_p:
        out.append(p)
        p *= 2
    return out


# ------------------------------------------------------------------------------------------------
def exp_strong(a):
    w = Writer("strong")
    cfg = price_cfg(a.n)
    for p in cores_list(a.max_p):
        # pure-MPI and pure-OpenMP curves, plus the hybrid split for p >= 4
        splits = {(p, 1), (1, p)}
        if p >= 4:
            splits.add((p // 2, 2))
        for P, T in sorted(splits):
            measure(w, "strong", cfg, P, T, a.reps)
    w.close()


def exp_weak(a):
    w = Writer("weak")
    for p in cores_list(a.max_p):
        for P, T in sorted({(p, 1), (1, p)}):
            measure(w, "weak", price_cfg(a.n0 * p), P, T, a.reps)
    w.close()


def exp_hybrid(a):
    w = Writer("hybrid_grid")
    for p in [4, 8]:
        if p > HW_THREADS:
            continue
        P = p
        while P >= 1:
            measure(w, "hybrid_grid", price_cfg(a.n), P, p // P, a.reps)
            P //= 2
    w.close()


def exp_serial(a):
    """Plain serial implementation vs engine at (1,1): sanity baseline for speedup."""
    d = RESULTS / "serial"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for rep in range(0, a.reps + 1):
        p = subprocess.run(["taskset", "-c", "0", SERIAL, str(int(a.n)), "42"], capture_output=True, text=True, check=True)
        j = json.loads(p.stdout)
        rows.append({"rep": rep, "warmup": int(rep == 0), "N": j["paths"], "wall_s": j["wall_s"],
                     "estimate": j["estimate"], "std_error": j["std_error"], "bs": j["bs"]})
        log(f"serial rep={rep} {j['wall_s']:.3f}s")
    with open(d / "serial.csv", "w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        cw.writeheader()
        cw.writerows(rows)


def exp_chunk(a):
    w = Writer("chunk_size")
    for c in [1024, 4096, 16384, 65536, 262144, 1048576]:
        cfg = price_cfg(a.n, chunk=c)
        measure(w, "chunk_size", cfg, 2, 2, a.reps, extra={"chunk": c})
        cfgd = price_cfg(a.n, chunk=c, det=True)
        measure(w, "chunk_size", cfgd, 2, 2, a.reps, extra={"chunk": c})
    w.close()


def exp_vr(a):
    """RQ2: std error vs wall time for each variance-reduction setting; CI coverage across seeds."""
    w = Writer("variance_reduction")
    settings = [(), ("antithetic",), ("control_variate",), ("antithetic", "control_variate")]
    Ns = [int(x) for x in a.ns.split(",")]
    P, T = 1, min(PHYS_CORES, 4)
    for vr in settings:
        for N in Ns:
            for seed in range(1, a.seeds + 1):
                cfg = price_cfg(N, seed=seed, vr=vr)
                r = run_engine(cfg, P, T)
                w.add(row("variance_reduction", cfg, r, P, T, seed,
                          extra={"vrf": r["variance_reduction"]["vrf"], "z": r["reference"]["z_score"]}))
            log(f"vr={'+'.join(vr) or 'none'} N={N:.0e} done")
    # Asian arithmetic with geometric control variate (where CV shines)
    asian = {"type": "asian", "style": "call", "strike": 100.0, "steps": 12}
    for vr in settings:
        for N in Ns[:-1]:
            for seed in range(1, min(a.seeds, 10) + 1):
                cfg = price_cfg(N, seed=seed, vr=vr, option=asian)
                r = run_engine(cfg, P, T)
                rr = row("variance_reduction_asian", cfg, r, P, T, seed, extra={"vrf": r["variance_reduction"]["vrf"]})
                w.add(rr)
            log(f"asian vr={'+'.join(vr) or 'none'} N={N:.0e} done")
    w.close()


def exp_repro(a):
    """RQ3: (a) deterministic hash equality, (b) fast-mode deviation, (c) mt19937 baseline."""
    w = Writer("reproducibility")
    configs = [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (4, 1), (2, 4), (4, 2), (8, 1)]
    N = int(a.n)
    for rng, det in [("philox", True), ("philox", False), ("mt19937", True)]:
        for P, T in configs:
            cfg = price_cfg(N, seed=2024, vr=("antithetic", "control_variate") if rng == "philox" else (),
                            det=det, rng=rng)
            r = run_engine(cfg, P, T, binary=BIN_REPRO, bind=False)
            w.add(row("reproducibility", cfg, r, P, T, 1, extra={"mode": f"{rng}-{'det' if det else 'fast'}",
                                                                   "flags": r["environment"]["flags"]}))
        log(f"repro {rng} det={det} done")
    w.close()
    stream_tests()


def stream_tests():
    """RQ3(d): Philox stream independence — correlation between path ranges and chi-square uniformity."""
    sys.path.insert(0, str(ROOT / "bench"))
    import stream_checks  # noqa: E402
    out = stream_checks.run_all(BIN_REPRO)
    (RESULTS / "reproducibility" / "stream_tests.json").write_text(json.dumps(out, indent=2))
    log(f"stream tests: {out['summary']}")


def exp_var(a):
    """RQ4: histogram VaR vs exact sorted quantile vs analytic; bytes communicated."""
    w = Writer("var_study")
    single = {"assets": [{"name": "SPY", "s0": 100.0, "mu": 0.07, "sigma": 0.25}], "weights": [1000.0],
              "horizon": 10 / 252, "confidence": 0.99}
    for N in [100_000, 1_000_000, 10_000_000]:
        for bins in [64, 256, 1024, 4096]:
            for refine in (False, True):
                for seed in range(1, a.seeds + 1):
                    cfg = {"task": "var", "sim": {"paths": N, "seed": seed, "deterministic": True},
                           "var": dict(single, bins=bins, refine=refine, exact_reference=True)}
                    r = run_engine(cfg, 2, 2)
                    rr = row("var_study", cfg, r, 2, 2, seed, extra={
                        "bins": bins, "refine": refine, "var": r["var"], "es": r["es"],
                        "exact_var": r["exact"]["var"], "exact_es": r["exact"]["es"],
                        "analytic_var": r["reference"]["var"], "analytic_es": r["reference"]["es"],
                        "err_exact": r["exact"]["abs_error_var"], "err_bins": r["exact"]["error_in_bin_widths"],
                        "bin_width": r["histogram"]["quantization_bound"], "ci_lo": r["ci95"][0], "ci_hi": r["ci95"][1],
                        "within_ci": r["reference"]["within_ci"],
                        "hist_bytes_per_rank": r["parallel"]["histogram_bytes_per_rank"]})
                    rr["estimate"] = r["var"]
                    w.add(rr)
            log(f"var N={N:.0e} done")
    # Large N: analytic only (no exact gather), scaling of communication with N and P.
    for N in [100_000_000, 1_000_000_000]:
        for P, T in [(1, 4), (2, 2), (4, 1)]:
            cfg = {"task": "var", "sim": {"paths": N, "seed": 1, "deterministic": False},
                   "var": dict(single, bins=4096, refine=True)}
            r = run_engine(cfg, P, T)
            rr = row("var_study_large", cfg, r, P, T, 1, extra={
                "bins": 4096, "refine": True, "var": r["var"], "analytic_var": r["reference"]["var"],
                "err_analytic": r["reference"]["abs_error_var"], "ci_lo": r["ci95"][0], "ci_hi": r["ci95"][1],
                "within_ci": r["reference"]["within_ci"], "bin_width": r["histogram"]["quantization_bound"],
                "hist_bytes_per_rank": r["parallel"]["histogram_bytes_per_rank"]})
            rr["estimate"] = r["var"]
            w.add(rr)
            log(f"var large N={N:.0e} P={P} T={T} {r['timing']['total_s']:.2f}s")
    w.close()


def exp_smoke(a):
    """Small, fast versions of strong + hybrid grid (< 2 min)."""
    global RESULTS
    RESULTS = RESULTS / "smoke"
    w = Writer("strong")
    for P, T in [(1, 1), (2, 1), (1, 2), (2, 2)]:
        measure(w, "strong", price_cfg(5_000_000), P, T, 2)
    w.close()
    w = Writer("hybrid_grid")
    for P, T in [(4, 1), (2, 2), (1, 4)]:
        measure(w, "hybrid_grid", price_cfg(5_000_000), P, T, 2)
    w.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["strong", "weak", "hybrid", "vr", "repro", "var", "chunk", "serial", "smoke"])
    ap.add_argument("--n", type=float, default=1e9)
    ap.add_argument("--n0", type=float, default=2.5e8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-p", type=int, default=HW_THREADS)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--ns", default="100000,1000000,10000000,100000000")
    a = ap.parse_args()
    a.n = int(a.n)
    a.n0 = int(a.n0)
    {"strong": exp_strong, "weak": exp_weak, "hybrid": exp_hybrid, "vr": exp_vr, "repro": exp_repro,
     "var": exp_var, "chunk": exp_chunk, "serial": exp_serial, "smoke": exp_smoke}[a.exp](a)


if __name__ == "__main__":
    main()
