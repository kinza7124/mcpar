#!/usr/bin/env python3
"""Generate the IEEE paper's figures (vector PDF, single-column width) from bench/results/summary/*.csv."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "bench" / "results" / "summary"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical order (blue, orange, aqua, yellow)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": 0.3,
                     "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.4, "lines.markersize": 4, "pdf.fonttype": 42})
W, H = 3.45, 2.2


def rows(name):
    def conv(v):
        try:
            return float(v)
        except ValueError:
            return v
    return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(open(S / name))]


def smt_band(ax):
    ax.axvspan(4.1, 8.6, color="#9AA3B5", alpha=0.15, lw=0)
    ax.text(6.3, ax.get_ylim()[1] * 0.93, "SMT", ha="center", fontsize=7, color="#555")


# Fig: strong scaling speedup + efficiency
st = rows("strong_summary.csv")
fam = [("pure MPI ($P{\\times}1$)", lambda r: r["T"] == 1, C[0], "o"),
       ("pure OpenMP ($1{\\times}T$)", lambda r: r["P"] == 1, C[1], "s"),
       ("hybrid ($P{\\times}2$)", lambda r: r["T"] == 2 and r["P"] > 1, C[2], "^")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 1.9))
for name, f, c, m in fam:
    rs = sorted([r for r in st if f(r)], key=lambda r: r["p"])
    a1.plot([r["p"] for r in rs], [r["speedup"] for r in rs], marker=m, color=c, label=name)
    rs2 = [r for r in rs if r["p"] > 1]
    a2.plot([r["p"] for r in rs2], [r["efficiency"] for r in rs2], marker=m, color=c)
a1.plot([1, 8], [1, 8], "--", color="#888", lw=1, label="ideal")
a1.set(xlabel="cores $p=P\\cdot T$", ylabel="speedup", xticks=[1, 2, 4, 8], ylim=(0, 8.4))
a2.set(xlabel="cores $p$", ylabel="efficiency $S/p$", xticks=[2, 4, 8], ylim=(0, 1.05))
smt_band(a1)
smt_band(a2)
fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02),
           handlelength=1.6, columnspacing=0.8)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(OUT / "strong.pdf", bbox_inches="tight")

# Fig: weak scaling
wk = rows("weak_summary.csv")
fig, ax = plt.subplots(figsize=(W, 1.7))
for (name, f, c, m) in fam[:2]:
    rs = sorted([r for r in wk if f(r)], key=lambda r: r["p"])
    ax.errorbar([r["p"] for r in rs], [r["mean_s"] for r in rs], yerr=[r["std_s"] for r in rs], marker=m, color=c,
                label=name, capsize=2, elinewidth=0.8)
ax.set(xlabel="cores $p$ ($N = 2.5\\cdot10^8\\,p$)", ylabel="wall time (s)", xticks=[1, 2, 4, 8], ylim=(0, 32))
smt_band(ax)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "weak.pdf", bbox_inches="tight")

# Fig: RQ1 bars
hy = rows("hybrid_summary.csv")
fig, ax = plt.subplots(figsize=(W, 1.8))
x = 0
ticks, labels = [], []
for i, p in enumerate([4, 8]):
    rs = sorted([r for r in hy if r["p"] == p], key=lambda r: r["P"])
    for r in rs:
        ax.bar(x, r["mean_s"], yerr=r["std_s"], color=C[i], width=0.7, capsize=2, error_kw={"elinewidth": 0.8},
               label=f"$p={p}$" if r is rs[0] else None)
        ax.plot(x, r["min_s"], "_", color="k", ms=8, mew=1)
        ticks.append(x)
        labels.append(f"{int(r['P'])}×{int(r['T'])}")
        x += 1
    x += 0.6
ax.set_xticks(ticks, labels)
ax.set(ylabel="wall time (s)", xlabel="split $P\\times T$  (bar: mean ± sd of 5 runs; tick: minimum)")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "rq1.pdf", bbox_inches="tight")

# Fig: RQ2 error vs time
vr = [r for r in rows("vr_summary.csv") if r["exp"] == "variance_reduction"]
fig, ax = plt.subplots(figsize=(W, 2.2))
names = [("none", "plain"), ("antithetic", "antithetic"), ("control_variate", "control variate"),
         ("antithetic+control_variate", "antithetic + CV")]
for (k, lab), c, m in zip(names, C, "osD^"):
    rs = sorted([r for r in vr if r["vr"] == k], key=lambda r: r["N"])
    ax.loglog([r["mean_wall_s"] for r in rs], [r["mean_std_error"] for r in rs], marker=m, color=c, label=lab)
none = sorted([r for r in vr if r["vr"] == "none"], key=lambda r: r["N"])
t0, s0 = none[0]["mean_wall_s"], none[0]["mean_std_error"]
tm = max(r["mean_wall_s"] for r in vr)
ax.loglog([t0, tm], [s0, s0 * (t0 / tm) ** 0.5], "--", color="#888", lw=1, label="slope $-1/2$")
ax.set(xlabel="wall time (s), 4 threads", ylabel="standard error")
ax.legend(frameon=False, loc="lower left", fontsize=6.5)
fig.tight_layout()
fig.savefig(OUT / "rq2.pdf", bbox_inches="tight")

# Fig: RQ4 error vs bins
va = [r for r in rows("var_summary.csv") if r["exp"] == "var_study"]
fig, ax = plt.subplots(figsize=(W, 2.2))
for N, c in zip([1e5, 1e6, 1e7], C):
    for ref, ls, m in [("False", ":", "o"), ("True", "-", "s")]:
        rs = sorted([r for r in va if r["N"] == N and r["refine"] == ref], key=lambda r: r["bins"])
        ax.loglog([r["bins"] for r in rs], [r["mean_abs_err_exact"] for r in rs], ls=ls, marker=m, color=c,
                  label=f"$N=10^{int(round(__import__('math').log10(N)))}$, {'refined' if ref == 'True' else 'coarse'}")
ax.set(xlabel="histogram bins $B$", ylabel="mean $|\\widehat{\\mathrm{VaR}}-\\mathrm{VaR}_{\\mathrm{sort}}|$")
ax.set_xticks([64, 256, 1024, 4096], ["64", "256", "1024", "4096"])
ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.25), columnspacing=0.8)
fig.tight_layout()
fig.savefig(OUT / "rq4.pdf", bbox_inches="tight")

# Fig: concurrency (frequency) check
lc = ROOT / "bench" / "results" / "logic_checks" / "logic_checks.json"
if lc.exists():
    d = json.loads(lc.read_text())["concurrent_serial"]
    ks = sorted(int(k) for k in d)
    fig, ax = plt.subplots(figsize=(W, 1.6))
    ax.bar([str(k) for k in ks], [d[str(k)]["mean_s"] for k in ks], yerr=[d[str(k)]["sd_s"] for k in ks],
           color=C[0], width=0.55, capsize=2)
    for i, k in enumerate(ks):
        ax.text(i, d[str(k)]["mean_s"] * 1.02, f"×{d[str(k)]['slowdown_vs_alone']:.2f}", ha="center", fontsize=7)
    ax.set(xlabel="concurrent independent processes (1 per core)", ylabel="time per process (s)")
    ax.set_ylim(0, max(d[str(k)]["mean_s"] for k in ks) * 1.2)
    fig.tight_layout()
    fig.savefig(OUT / "concurrency.pdf", bbox_inches="tight")
# Fig: RQ3 reproducibility, deviation of each (P,T) configuration from the 1x1 run in standard errors
rp = rows("repro_summary.csv")
fig, ax = plt.subplots(figsize=(W, 2.0))
modes = [("mt19937-det", "mt19937, per thread", C[1], "o"), ("philox-fast", "Philox, fast", C[2], "s"),
         ("philox-det", "Philox, deterministic", C[0], "D")]
cfg_order = ["1x1", "1x2", "1x4", "2x1", "2x2", "4x1", "2x4", "4x2", "8x1"]
rr = {r["mode"]: [] for r in rp}
for r in rp:
    rr[r["mode"]].append(r)
se = {}  # per-mode standard error of the N=1e8 estimate (mt19937 runs are without variance reduction)
for r in csv.DictReader(open(ROOT / "bench" / "results" / "reproducibility" / "reproducibility.csv")):
    se[r["extra"].split('"mode": "')[1].split('"')[0]] = float(r["std_error"])
for off, (mode, lab, c, m) in zip([-0.18, 0.0, 0.18], modes):
    rs = {f"{int(r['P'])}x{int(r['T'])}": r for r in rr[mode]}
    base = rs["1x1"]["estimate"]
    ax.plot([i + off for i in range(len(cfg_order))], [(rs[k]["estimate"] - base) / se[mode] for k in cfg_order],
            m, color=c, label=lab, ms=4, ls="none")
ax.axhline(0, color="#888", lw=0.8)
ax.set_xticks(range(len(cfg_order)), [k.replace("x", "×") for k in cfg_order], fontsize=6.5)
ax.set(xlabel="configuration $P\\times T$ ($N=10^8$, seed 2024)", ylabel="deviation (SE)", ylim=(-1.0, 0.7))
ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=0.8,
          handletextpad=0.3)
fig.tight_layout()
fig.savefig(OUT / "rq3.pdf", bbox_inches="tight")
print("figures in", OUT)
