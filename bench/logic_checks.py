#!/usr/bin/env python3
"""Checks that test the report's causal claims instead of asserting them.

1. Frequency/shared-resource test: run the plain serial pricer alone, then 2 and 4 independent copies at once
   pinned to different physical cores. No MPI, no OpenMP, no communication. If each copy slows down, the
   efficiency loss in the strong-scaling runs comes from the hardware (clock/power/shared resources), not from
   the parallel engine.
2. Engine overhead test: engine at 1 rank x 1 thread with the same workload as the serial loop.
3. RQ1 significance: Welch t-tests between the splits of each core budget (raw runs, warm-ups excluded).
Writes bench/results/logic_checks/logic_checks.json.
"""
import csv
import json
import os
import statistics as st
import subprocess
import time
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "bench" / "results"
SERIAL = str(ROOT / "build-native" / "cli" / "mcserial")
ENGINE = str(ROOT / "build-native" / "cli" / "mcpricer")
N = 100_000_000
CORES = [0, 2, 4, 6]  # one hardware thread on each physical core (hwt pairs are (0,1),(2,3),...)
REPS = 3


def run_copies(k):
    """Start k serial copies at once on k physical cores; return their wall times."""
    procs = [subprocess.Popen(["taskset", "-c", str(CORES[i]), SERIAL, str(N), str(100 + i)],
                              stdout=subprocess.PIPE, text=True) for i in range(k)]
    return [json.loads(p.communicate()[0])["wall_s"] for p in procs]


def main():
    out = {"N_per_copy": N, "cores": CORES, "reps": REPS}
    # warm-up
    run_copies(1)
    conc = {}
    for k in (1, 2, 4):
        ts = []
        for _ in range(REPS):
            ts += run_copies(k)
        conc[k] = {"mean_s": st.mean(ts), "sd_s": st.stdev(ts), "runs": len(ts)}
        print(f"{k} concurrent copies: {conc[k]['mean_s']:.3f} ± {conc[k]['sd_s']:.3f} s per copy", flush=True)
    for k in conc:
        conc[k]["slowdown_vs_alone"] = conc[k]["mean_s"] / conc[1]["mean_s"]
        conc[k]["implied_max_efficiency"] = conc[1]["mean_s"] / conc[k]["mean_s"]
    out["concurrent_serial"] = conc

    # engine overhead at 1x1 vs the plain loop (same N, same seed family, no variance reduction)
    cfg = {"task": "price", "model": {"s0": 100, "r": 0.05, "sigma": 0.2, "T": 1},
           "option": {"type": "european", "strike": 100}, "sim": {"paths": N, "seed": 42}}
    eng = []
    for _ in range(REPS):
        p = subprocess.run(["taskset", "-c", "0", ENGINE, "--config", "-", "--threads", "1", "-q"],
                           input=json.dumps(cfg), capture_output=True, text=True, check=True)
        eng.append(json.loads(p.stdout)["timing"]["total_s"])
    out["engine_1x1_vs_serial"] = {"engine_mean_s": st.mean(eng), "serial_mean_s": conc[1]["mean_s"],
                                   "ratio": st.mean(eng) / conc[1]["mean_s"]}
    print("engine/serial:", out["engine_1x1_vs_serial"], flush=True)

    # RQ1 significance (Welch t-test, two-sided) between every pair of splits of one budget
    rows = [r for r in csv.DictReader(open(RES / "hybrid_grid" / "hybrid_grid.csv")) if r["warmup"] == "0"]
    by = {}
    for r in rows:
        by.setdefault(int(r["p"]), {}).setdefault(f"{r['P']}x{r['T']}", []).append(float(r["wall_s"]))
    tests = []
    for p, splits in sorted(by.items()):
        names = sorted(splits)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = splits[names[i]], splits[names[j]]
                t, pv = stats.ttest_ind(a, b, equal_var=False)
                tests.append({"p": p, "a": names[i], "b": names[j], "mean_a": st.mean(a), "mean_b": st.mean(b),
                              "diff_pct": 100 * (st.mean(a) / st.mean(b) - 1), "t": float(t), "p_value": float(pv)})
    m = len(tests)
    for t in tests:
        t["p_bonferroni"] = min(1.0, t["p_value"] * m)
    out["rq1_welch"] = tests
    out["rq1_any_significant_bonferroni_0.05"] = any(t["p_bonferroni"] < 0.05 for t in tests)
    for t in tests:
        print(f"p={t['p']} {t['a']} vs {t['b']}: {t['diff_pct']:+.1f}%  p={t['p_value']:.3f}  (Bonf. {t['p_bonferroni']:.3f})")
    d = RES / "logic_checks"
    d.mkdir(exist_ok=True)
    (d / "logic_checks.json").write_text(json.dumps(out, indent=2))
    print("wrote", d / "logic_checks.json")


if __name__ == "__main__":
    main()
