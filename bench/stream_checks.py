"""RQ3(d): Philox stream-independence and uniformity checks (numpy + scipy).

Streams are drawn from the real engine generator via the `mcrng` tool:
  * cross-correlation between disjoint path ranges (what different ranks/chunks would use),
  * correlation between adjacent seeds and between blocks of the same path,
  * lag-1 autocorrelation within a stream,
  * chi-square uniformity (1000 bins) and 2-D serial-pair chi-square (32x32),
  * Kolmogorov-Smirnov against U(0,1).
A pass means p > 0.001 (or |r| < 4/sqrt(n) for correlations).
"""
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import stats

N = 2_000_000  # paths per stream -> 4M uniforms


def draw(binary, seed, first, n=N, block=0):
    mcrng = str(Path(binary).parent / "mcrng")
    out = subprocess.run([mcrng, str(seed), str(first), str(n), str(block)], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<f8")


def corr_test(name, a, b):
    r = float(np.corrcoef(a, b)[0, 1])
    bound = 4 / np.sqrt(len(a))
    return {"test": name, "r": r, "bound_4sigma": float(bound), "pass": bool(abs(r) < bound)}


def chi2_uniform(name, u, bins=1000):
    counts, _ = np.histogram(u, bins=bins, range=(0, 1))
    chi2, p = stats.chisquare(counts)
    return {"test": name, "chi2": float(chi2), "dof": bins - 1, "p": float(p), "pass": bool(p > 1e-3)}


def chi2_pairs(name, u, k=32):
    x, y = u[0::2], u[1::2]
    h, _, _ = np.histogram2d(x, y, bins=k, range=[[0, 1], [0, 1]])
    chi2, p = stats.chisquare(h.ravel())
    return {"test": name, "chi2": float(chi2), "dof": k * k - 1, "p": float(p), "pass": bool(p > 1e-3)}


def run_all(binary):
    res = []
    s0 = draw(binary, 2024, 0)
    s1 = draw(binary, 2024, 1 << 32)           # far-away path range (another "rank")
    s2 = draw(binary, 2024, N)                 # adjacent path range (next chunk block)
    s3 = draw(binary, 2025, 0)                 # adjacent seed, same path ids
    s4 = draw(binary, 2024, 0, block=1)        # next block of the same paths (time step 2)
    res.append(corr_test("corr(path range [0,N), [2^32, 2^32+N))", s0, s1))
    res.append(corr_test("corr(path range [0,N), [N, 2N))", s0, s2))
    res.append(corr_test("corr(seed 2024, seed 2025; same path ids)", s0, s3))
    res.append(corr_test("corr(block 0, block 1; same paths)", s0, s4))
    res.append(corr_test("lag-1 autocorrelation", s0[:-1], s0[1:]))
    res.append(chi2_uniform("chi-square uniformity (1000 bins)", s0))
    res.append(chi2_uniform("chi-square uniformity, far range", s1))
    res.append(chi2_pairs("2-D serial pair chi-square (32x32)", s0))
    ks = stats.kstest(s0, "uniform")
    res.append({"test": "KS vs U(0,1)", "D": float(ks.statistic), "p": float(ks.pvalue), "pass": bool(ks.pvalue > 1e-3)})
    passed = sum(r["pass"] for r in res)
    return {"n_uniforms_per_stream": int(len(s0)), "tests": res,
            "summary": f"{passed}/{len(res)} passed", "practrand": "not run (not installable offline); see report"}


if __name__ == "__main__":
    import sys
    print(json.dumps(run_all(sys.argv[1]), indent=2))
