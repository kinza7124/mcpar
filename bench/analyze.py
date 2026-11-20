#!/usr/bin/env python3
"""Summarise raw benchmark CSVs into bench/results/summary/*.csv and summary.json (stdlib only).

Speedup S = T(1,1) / T(P,T) (same binary, same workload; means of measured runs, warm-ups excluded),
efficiency E = S / p, Karp-Flatt serial fraction e = (1/S - 1/p) / (1 - 1/p).
"""
import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(Path(__file__).resolve().parent / "results"))
A = ap.parse_args()
R = Path(A.results)
OUT = R / "summary"
OUT.mkdir(parents=True, exist_ok=True)
summary = {}


def read(path):
    p = R / path
    if not p.exists():
        return []
    with open(p) as f:
        return [r for r in csv.DictReader(f)]


def write(name, rows):
    if not rows:
        return
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT / name)


def timing_groups(rows, key=lambda r: (int(r["P"]), int(r["T"]), int(r["N"]))):
    g = defaultdict(list)
    for r in rows:
        if r["warmup"] == "1":
            continue
        g[key(r)].append(r)
    return g


def stats_of(rs):
    w = [float(r["wall_s"]) for r in rs]
    sim = [float(r["simulate_s"]) for r in rs]
    red = [float(r["reduce_s"]) for r in rs]
    return {"runs": len(w), "mean_s": st.mean(w), "std_s": st.stdev(w) if len(w) > 1 else 0.0, "min_s": min(w),
            "simulate_mean_s": st.mean(sim), "reduce_mean_s": st.mean(red)}


def scaling(rows, t11=None, exp=""):
    g = timing_groups(rows)
    base = t11
    if base is None:
        ones = [k for k in g if k[0] == 1 and k[1] == 1]
        base = stats_of(g[ones[0]])["mean_s"] if ones else None
    out = []
    for (P, T, N), rs in sorted(g.items(), key=lambda kv: (kv[0][0] * kv[0][1], -kv[0][0])):
        s = stats_of(rs)
        p = P * T
        row = {"exp": exp, "P": P, "T": T, "p": p, "N": N, "smt": rs[0]["smt"], **s}
        if base:
            S = base / s["mean_s"]
            row.update(speedup=S, efficiency=S / p,
                       karp_flatt=((1 / S - 1 / p) / (1 - 1 / p)) if p > 1 else "")
        out.append(row)
    return out, base


# ---- strong / hybrid / serial -------------------------------------------------------------------
strong_rows = read("strong/strong.csv")
strong, t11 = scaling(strong_rows, exp="strong")
write("strong_summary.csv", strong)
hyb, _ = scaling(read("hybrid_grid/hybrid_grid.csv"), t11=t11, exp="hybrid_grid")
write("hybrid_summary.csv", hyb)
summary["t11_s"] = t11
if hyb:
    best = {}
    for r in hyb:
        if r["p"] not in best or r["mean_s"] < best[r["p"]]["mean_s"]:
            best[r["p"]] = r
    summary["rq1_best_split"] = {str(p): f"{r['P']}x{r['T']} ({r['mean_s']:.3f}s)" for p, r in best.items()}

serial = [r for r in read("serial/serial.csv") if r["warmup"] == "0"]
if serial:
    ser_mean = st.mean(float(r["wall_s"]) for r in serial)
    summary["serial"] = {"N": int(serial[0]["N"]), "mean_s": ser_mean,
                         "std_s": st.stdev(float(r["wall_s"]) for r in serial) if len(serial) > 1 else 0}
    if t11 and strong:
        n_strong = strong[0]["N"]
        ser_scaled = ser_mean * n_strong / int(serial[0]["N"])
        summary["serial"]["scaled_to_strong_N_s"] = ser_scaled
        summary["serial"]["engine_1x1_over_serial"] = t11 / ser_scaled
        best = min(strong, key=lambda r: r["mean_s"])
        summary["serial"]["best_speedup_vs_serial"] = ser_scaled / best["mean_s"]

# ---- weak -------------------------------------------------------------------------------------
wrows = read("weak/weak.csv")
if wrows:
    g = timing_groups(wrows)
    out = []
    base = None
    for (P, T, N), rs in sorted(g.items(), key=lambda kv: (kv[0][0] * kv[0][1], -kv[0][0])):
        s = stats_of(rs)
        if P * T == 1:
            base = s["mean_s"]
        out.append({"exp": "weak", "P": P, "T": T, "p": P * T, "N": N, "smt": rs[0]["smt"], **s,
                    "weak_efficiency": (base / s["mean_s"]) if base else "",
                    "throughput_paths_per_s": N / s["mean_s"]})
    write("weak_summary.csv", out)

# ---- chunk size ---------------------------------------------------------------------------------
crows = read("chunk_size/chunk_size.csv")
if crows:
    g = timing_groups(crows, key=lambda r: (int(r["chunk_size"]), int(r["det"])))
    out = [{"chunk_size": c, "det": d, **stats_of(rs), "comm_bytes": rs[0]["comm_bytes"]} for (c, d), rs in sorted(g.items())]
    write("chunk_summary.csv", out)
    fast = [r for r in out if r["det"] == 0]
    summary["best_chunk_size"] = min(fast, key=lambda r: r["mean_s"])["chunk_size"]

# ---- RQ2 variance reduction -------------------------------------------------------------------
vrows = read("variance_reduction/variance_reduction.csv")
if vrows:
    g = defaultdict(list)
    for r in vrows:
        g[(r["exp"], r["vr"], int(r["N"]))].append(r)
    out = []
    for (exp, vr, N), rs in sorted(g.items()):
        ex = [json.loads(r["extra"]) for r in rs]
        errs = [float(r["estimate"]) - float(r["reference"]) for r in rs if r["reference"]]
        z = [e["z"] for e in ex if "z" in e]
        row = {"exp": exp, "vr": vr, "N": N, "seeds": len(rs),
               "mean_wall_s": st.mean(float(r["wall_s"]) for r in rs),
               "mean_std_error": st.mean(float(r["std_error"]) for r in rs),
               "empirical_sd": st.stdev(float(r["estimate"]) for r in rs) if len(rs) > 1 else "",
               "rmse_vs_ref": math.sqrt(st.mean(e * e for e in errs)) if errs else "",
               "ci_coverage": (sum(abs(v) < 1.959963984540054 for v in z) / len(z)) if z else "",
               "mean_vrf": st.mean(e["vrf"] for e in ex)}
        row["work_normalised_var"] = row["mean_std_error"] ** 2 * row["mean_wall_s"]  # lower is better
        out.append(row)
    # efficiency gain vs none at the same N: (se_none^2 * t_none) / (se^2 * t)
    base = {(r["exp"], r["N"]): r for r in out if r["vr"] == "none"}
    for r in out:
        b = base.get((r["exp"], r["N"]))
        r["efficiency_gain_vs_none"] = b["work_normalised_var"] / r["work_normalised_var"] if b else ""
    write("vr_summary.csv", out)
    eu = [r for r in out if r["exp"] == "variance_reduction"]
    summary["rq2"] = {r["vr"]: {"mean_vrf": round(r["mean_vrf"], 2), "coverage": r["ci_coverage"],
                                "efficiency_gain": round(r["efficiency_gain_vs_none"], 2)}
                      for r in eu if r["N"] == max(x["N"] for x in eu)}

# ---- RQ3 reproducibility ----------------------------------------------------------------------
rrows = read("reproducibility/reproducibility.csv")
if rrows:
    g = defaultdict(list)
    for r in rrows:
        g[json.loads(r["extra"])["mode"]].append(r)
    out = []
    ref = None
    for mode, rs in g.items():
        if mode == "philox-det":
            ref = float(rs[0]["estimate"])
    for mode, rs in g.items():
        ests = [float(r["estimate"]) for r in rs]
        base = ref if mode.startswith("philox") else ests[0]
        for r in rs:
            out.append({"mode": mode, "P": r["P"], "T": r["T"], "estimate": repr(float(r["estimate"])),
                        "result_hash": r["result_hash"][7:23],
                        "rel_dev_from_det": abs(float(r["estimate"]) - base) / abs(base),
                        "flags": json.loads(r["extra"]).get("flags", "")})
    write("repro_summary.csv", out)
    summary["rq3"] = {}
    for mode, rs in g.items():
        ests = [float(r["estimate"]) for r in rs]
        base = ref if mode.startswith("philox") else ests[0]
        summary["rq3"][mode] = {"configs": len(rs), "distinct_hashes": len({r["result_hash"] for r in rs}),
                                "max_rel_dev": max(abs(e - base) / abs(base) for e in ests),
                                "spread_in_std_errors": (max(ests) - min(ests)) / float(rs[0]["std_error"])}
    sp = R / "reproducibility" / "stream_tests.json"
    if sp.exists():
        summary["rq3"]["stream_tests"] = json.loads(sp.read_text())["summary"]

# ---- RQ4 VaR ------------------------------------------------------------------------------------
var_rows = read("var_study/var_study.csv")
if var_rows:
    g = defaultdict(list)
    for r in var_rows:
        e = json.loads(r["extra"])
        g[(r["exp"], int(r["N"]), e["bins"], e["refine"], int(r["P"]), int(r["T"]))].append((r, e))
    out = []
    for (exp, N, bins, refine, P, T), items in sorted(g.items()):
        es = [e for _, e in items]
        row = {"exp": exp, "N": N, "bins": bins, "refine": refine, "P": P, "T": T, "runs": len(items),
               "mean_var": st.mean(e["var"] for e in es), "bin_width": st.mean(e["bin_width"] for e in es),
               "mean_wall_s": st.mean(float(r["wall_s"]) for r, _ in items),
               "comm_bytes": st.mean(float(r["comm_bytes"]) for r, _ in items),
               "hist_bytes_per_rank": es[0]["hist_bytes_per_rank"],
               "analytic_var": es[0]["analytic_var"],
               "mean_abs_err_analytic": st.mean(abs(e["var"] - e["analytic_var"]) for e in es),
               "ci_coverage_analytic": st.mean(1.0 if e["within_ci"] else 0.0 for e in es),
               "mean_ci_halfwidth": st.mean((e["ci_hi"] - e["ci_lo"]) / 2 for e in es)}
        if "exact_var" in es[0]:
            row["mean_abs_err_exact"] = st.mean(e["err_exact"] for e in es)
            row["max_err_in_bins"] = max(e["err_bins"] for e in es)
            row["mean_abs_err_es_exact"] = st.mean(abs(e["es"] - e["exact_es"]) for e in es)
        out.append(row)
    write("var_summary.csv", out)
    ref = [r for r in out if r["exp"] == "var_study" and r["refine"] and r.get("max_err_in_bins") is not None]
    summary["rq4"] = {"max_err_in_refined_bins": max(r["max_err_in_bins"] for r in ref) if ref else None}

(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))
