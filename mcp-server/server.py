"""mcpar MCP server: price options, compute VaR and run benchmarks on the hybrid MPI+OpenMP engine.

Transport: stdio.  Run:  MCPAR_BIN=/path/to/mcpricer python server.py
Environment (all optional except MCPAR_BIN):
  MCPAR_BIN                 path to the mcpricer binary (required)
  MCPAR_MPIRUN              mpirun executable (default "mpirun"; "none" = run the binary directly, 1 rank)
  MCPAR_MPIRUN_ARGS         extra mpirun args (default "--bind-to none --oversubscribe")
  MCPAR_JOBS_DIR            job storage (default <repo>/jobs)
  MCPAR_RESULTS             benchmark results shown by mcpar://benchmarks/latest (default <repo>/bench/results)
  MCPAR_MAX_RANKS=8  MCPAR_MAX_THREADS=8  MCPAR_MAX_PATHS=5e9  MCPAR_MAX_RUNTIME_S=600
  MCPAR_MAX_CONCURRENT_JOBS=2  MCPAR_SYNC_PATHS=5e7
"""
from __future__ import annotations

import csv
import json
import math
import os
import shlex
import sys
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jobs import JobManager, Limits  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
Z95 = 1.959963984540054

mcp = MCPServer(
    name="mcpar",
    instructions=(
        "Monte Carlo option pricing and Value-at-Risk on a hybrid MPI + OpenMP engine. "
        "Use black_scholes for instant closed-form prices. price_option / compute_var run the parallel engine: "
        "small runs return results directly, large runs return a job_id (poll get_job_status, then get_job_result). "
        "Always report the standard error / confidence interval with any Monte Carlo number."
    ),
)

_manager: JobManager | None = None


def manager() -> JobManager:
    global _manager
    if _manager is None:
        _manager = JobManager(Path(os.environ.get("MCPAR_JOBS_DIR", REPO / "jobs")), Limits.from_env())
    return _manager


def engine_bin() -> str:
    b = os.environ.get("MCPAR_BIN")
    if not b:
        raise ToolError("MCPAR_BIN is not set: point it at the mcpricer binary (e.g. build/cli/mcpricer)")
    if not (Path(b).is_file() and os.access(b, os.X_OK)):
        raise ToolError(f"MCPAR_BIN={b!r} is not an executable file")
    return b


def mpirun_argv(ranks: int) -> list[str]:
    mpirun = os.environ.get("MCPAR_MPIRUN", "mpirun")
    if mpirun == "none":
        if ranks != 1:
            raise ToolError("MCPAR_MPIRUN=none only supports ranks=1")
        return []
    extra = shlex.split(os.environ.get("MCPAR_MPIRUN_ARGS", "--bind-to none --oversubscribe"))
    return [mpirun, "-np", str(ranks), *extra]


# ----------------------------------------------------------------------------------------------
# Validation helpers: every limit violation is rejected with an actionable message (never truncated).
# ----------------------------------------------------------------------------------------------
def check_limits(paths: float, ranks: int, threads: int) -> None:
    L = manager().limits
    if not (isinstance(paths, (int, float)) and math.isfinite(paths)) or paths < 1 or paths != int(paths):
        raise ToolError(f"paths must be a positive integer (got {paths!r})")
    if paths > L.max_paths:
        raise ToolError(f"paths={paths:.3g} exceeds the limit MCPAR_MAX_PATHS={L.max_paths:.3g}; "
                        "request fewer paths or raise the limit in the server environment")
    if not 1 <= ranks <= L.max_ranks:
        raise ToolError(f"ranks={ranks} is outside [1, {L.max_ranks}] (MCPAR_MAX_RANKS)")
    if not 1 <= threads <= L.max_threads:
        raise ToolError(f"threads={threads} is outside [1, {L.max_threads}] (MCPAR_MAX_THREADS)")


def positive(name: str, v: float, allow_zero: bool = False) -> None:
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        raise ToolError(f"{name} must be {'>= 0' if allow_zero else '> 0'} (got {v})")


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def _fmt(x: float, d: int = 6) -> str:
    return f"{x:.{d}f}"


# ----------------------------------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------------------------------
@mcp.tool()
def black_scholes(s0: float, strike: float, r: float, sigma: float, T: float,
                  style: Literal["call", "put"] = "call") -> dict[str, Any]:
    """Closed-form Black-Scholes price and Greeks for a European option (instant, no MPI).

    Args: s0 spot, strike, r continuously-compounded risk-free rate (0.05 = 5%), sigma volatility
    (0.2 = 20%), T maturity in years, style call|put.
    Greeks: delta, gamma, vega (per 1.00 vol and per 1 vol-point), theta (per year and per calendar day),
    rho (per 1.00 rate).
    """
    positive("s0", s0)
    positive("strike", strike)
    positive("sigma", sigma)
    positive("T", T)
    if abs(r) > 1:
        raise ToolError("r must be in [-1, 1] (as a decimal, 0.05 = 5%)")
    vs = sigma * math.sqrt(T)
    d1 = (math.log(s0 / strike) + (r + 0.5 * sigma * sigma) * T) / vs
    d2 = d1 - vs
    df = math.exp(-r * T)
    if style == "call":
        price = s0 * norm_cdf(d1) - strike * df * norm_cdf(d2)
        delta = norm_cdf(d1)
        theta = -s0 * norm_pdf(d1) * sigma / (2 * math.sqrt(T)) - r * strike * df * norm_cdf(d2)
        rho = strike * T * df * norm_cdf(d2)
    else:
        price = strike * df * norm_cdf(-d2) - s0 * norm_cdf(-d1)
        delta = norm_cdf(d1) - 1
        theta = -s0 * norm_pdf(d1) * sigma / (2 * math.sqrt(T)) + r * strike * df * norm_cdf(-d2)
        rho = -strike * T * df * norm_cdf(-d2)
    gamma = norm_pdf(d1) / (s0 * vs)
    vega = s0 * norm_pdf(d1) * math.sqrt(T)
    out = {
        "price": price,
        "greeks": {"delta": delta, "gamma": gamma, "vega": vega, "vega_per_vol_point": vega / 100,
                   "theta_per_year": theta, "theta_per_day": theta / 365, "rho": rho},
        "d1": d1, "d2": d2,
        "params": {"s0": s0, "strike": strike, "r": r, "sigma": sigma, "T": T, "style": style},
        "method": "black_scholes_closed_form",
    }
    out["summary"] = (f"Black-Scholes {style}: price {price:.4f}; delta {delta:.4f}, gamma {gamma:.5f}, "
                      f"vega {vega / 100:.4f} per vol point, theta {theta / 365:.4f}/day.")
    return out


def _engine_job(kind: str, config: dict, ranks: int, threads: int, expected_work: float, params: dict):
    binary = engine_bin()
    L = manager().limits

    def argv(d: Path) -> list[str]:
        return [*mpirun_argv(ranks), binary, "--config", str(d / "config.json"), "--threads", str(threads),
                "--out", str(d / "result.json"), "-q"]

    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    return manager().create(kind, argv, config, params, timeout_s=L.max_runtime_s, env=env,
                            expected_work=expected_work, workers=ranks * threads)


async def _sync_or_async(job, paths: float) -> dict[str, Any]:
    L = manager().limits
    if paths <= L.sync_paths:
        await manager().wait(job)
        st = manager().status(job.job_id)
        if st["state"] != "done":
            raise ToolError(f"job {job.job_id} {st['state']}: {st['error']}")
        res = manager().result(job.job_id) or {}
        res = {k: v for k, v in res.items() if k != "convergence"}
        res["job_id"] = job.job_id
        res["summary"] = summarize(res)
        return res
    return {"job_id": job.job_id, "state": "queued", "mode": "async",
            "summary": (f"Large run ({paths:.3g} paths > MCPAR_SYNC_PATHS={L.sync_paths:.3g}) submitted as job "
                        f"{job.job_id}. Poll get_job_status, then get_job_result."),
            "params": job.params}


@mcp.tool()
async def price_option(
    s0: float = 100.0, strike: float = 100.0, r: float = 0.05, sigma: float = 0.2, T: float = 1.0,
    style: Literal["call", "put"] = "call",
    option_type: Literal["european", "asian", "barrier"] = "european",
    steps: int | None = None, barrier: float | None = None,
    average: Literal["arithmetic", "geometric"] = "arithmetic",
    paths: int = 1_000_000, ranks: int = 2, threads: int = 2, seed: int = 42,
    variance_reduction: list[Literal["antithetic", "control_variate"]] | None = None,
    deterministic: bool = True,
    normal: Literal["box_muller", "inverse_cdf"] = "box_muller",
    chunk_size: int = 65536,
) -> dict[str, Any]:
    """Price an option by Monte Carlo on the hybrid MPI+OpenMP engine (GBM model).

    option_type: european (closed-form Black-Scholes check), asian (discrete average over `steps` dates;
    arithmetic uses the geometric Asian as control variate), barrier (down-and-out call with level `barrier`,
    monitored at `steps` dates). paths = payoff evaluations (an antithetic pair counts as 2).
    Runs with paths <= MCPAR_SYNC_PATHS return the result directly (estimate, std_error, ci95, reference,
    timing, result_hash); larger runs return a job_id. deterministic=True gives a result that is bitwise
    identical for any ranks/threads split, and enables get_convergence.
    """
    check_limits(paths, ranks, threads)
    positive("s0", s0)
    positive("strike", strike, allow_zero=True)
    positive("sigma", sigma, allow_zero=True)
    positive("T", T)
    if chunk_size < 1:
        raise ToolError("chunk_size must be >= 1")
    if seed < 0:
        raise ToolError("seed must be >= 0")
    option: dict[str, Any] = {"type": option_type, "style": style, "strike": strike}
    if option_type == "european":
        if steps not in (None, 1) or barrier is not None:
            raise ToolError("european options take no steps/barrier; use option_type='asian' or 'barrier'")
        option["steps"] = 1
    else:
        option["steps"] = steps or (12 if option_type == "asian" else 252)
        if option_type == "asian":
            option["average"] = average
            if barrier is not None:
                raise ToolError("barrier is only valid for option_type='barrier'")
        else:
            if barrier is None:
                raise ToolError("option_type='barrier' requires a barrier level (down-and-out, below spot)")
            if style != "call":
                raise ToolError("only down-and-out calls are supported for barrier options")
            option["barrier"] = barrier
    vr = list(dict.fromkeys(variance_reduction or []))
    config = {
        "task": "price",
        "model": {"type": "gbm", "s0": s0, "r": r, "sigma": sigma, "T": T},
        "option": option,
        "sim": {"paths": int(paths), "seed": int(seed), "chunk_size": int(chunk_size), "rng": "philox",
                "normal": normal, "variance_reduction": vr, "deterministic": deterministic},
        "output": {"convergence_points": 20},
    }
    params = {"model": config["model"], "option": option, "paths": int(paths), "ranks": ranks, "threads": threads,
              "seed": seed, "variance_reduction": vr, "deterministic": deterministic}
    job = _engine_job("price", config, ranks, threads, expected_work=paths * option["steps"], params=params)
    return await _sync_or_async(job, paths)


@mcp.tool()
async def compute_var(
    assets: list[dict[str, Any]],
    weights: list[float],
    correlation: list[list[float]] | None = None,
    horizon: float = 1 / 252,
    confidence: float = 0.99,
    paths: int = 1_000_000, ranks: int = 2, threads: int = 2, seed: int = 42,
    bins: int = 4096, refine: bool = True, deterministic: bool = True,
) -> dict[str, Any]:
    """Portfolio Value at Risk and Expected Shortfall by Monte Carlo (correlated GBM, distributed histogram).

    assets: list of {"name": str, "s0": price, "mu": annual drift, "sigma": annual vol}.
    weights: units held of each asset (portfolio value = sum weights*s0). correlation: M x M matrix
    (identity if omitted). horizon in YEARS (1 trading day = 1/252 ~ 0.003968, 10 days = 10/252).
    confidence e.g. 0.95 or 0.99. Returns VaR, ES (as positive losses in currency units), a 95% CI for VaR,
    histogram quantisation bound, and for a single asset the analytic lognormal VaR for comparison.
    """
    check_limits(paths, ranks, threads)
    if not assets:
        raise ToolError("assets must be a non-empty list of {name, s0, mu, sigma}")
    if len(weights) != len(assets):
        raise ToolError(f"weights has {len(weights)} entries but there are {len(assets)} assets")
    clean = []
    for i, a in enumerate(assets):
        if not isinstance(a, dict) or "s0" not in a or "sigma" not in a:
            raise ToolError(f"assets[{i}] must be an object with at least s0 and sigma")
        clean.append({"name": str(a.get("name", f"asset{i}")), "s0": float(a["s0"]), "mu": float(a.get("mu", 0.0)),
                      "sigma": float(a["sigma"])})
    if not 0.5 < confidence < 1:
        raise ToolError("confidence must be in (0.5, 1), e.g. 0.99")
    positive("horizon", horizon)
    var = {"assets": clean, "weights": [float(w) for w in weights], "horizon": horizon, "confidence": confidence,
           "bins": bins, "refine": refine}
    if correlation is not None:
        var["correlation"] = correlation
    config = {"task": "var", "sim": {"paths": int(paths), "seed": int(seed), "deterministic": deterministic},
              "var": var}
    params = {"assets": clean, "weights": weights, "horizon": horizon, "confidence": confidence, "paths": int(paths),
              "ranks": ranks, "threads": threads, "seed": seed}
    job = _engine_job("var", config, ranks, threads, expected_work=paths * (2 if refine else 1) * len(clean),
                      params=params)
    return await _sync_or_async(job, paths)


BENCH_KINDS = {"strong": "strong", "weak": "weak", "hybrid_grid": "hybrid", "variance_reduction": "vr"}


@mcp.tool()
async def run_benchmark(kind: Literal["strong", "weak", "hybrid_grid", "variance_reduction"],
                        paths: int = 50_000_000, reps: int = 3, max_cores: int = 4, seeds: int = 5) -> dict[str, Any]:
    """Launch a benchmark campaign (always asynchronous; returns a job_id).

    strong: fixed `paths`, cores 1..max_cores (pure MPI, pure OpenMP, hybrid). weak: `paths` per core.
    hybrid_grid: every ranks x threads split of 4 (and 8) cores at `paths`. variance_reduction: none /
    antithetic / control / both at 1e5..1e7 paths over `seeds` seeds. get_job_result returns the summary table
    (speedup, efficiency, Karp-Flatt serial fraction, or VRF / CI coverage).
    """
    L = manager().limits
    check_limits(paths, 1, 1)
    if not 1 <= reps <= 10:
        raise ToolError("reps must be in [1, 10]")
    hw = os.cpu_count() or 1
    if not 1 <= max_cores <= min(L.max_ranks * L.max_threads, hw):
        raise ToolError(f"max_cores must be in [1, {min(L.max_ranks * L.max_threads, hw)}] "
                        f"(this machine has {hw} hardware threads; never oversubscribe for benchmarks)")
    if not 2 <= seeds <= 50:
        raise ToolError("seeds must be in [2, 50]")
    binary = engine_bin()
    harness = REPO / "bench" / "harness.py"
    analyze = REPO / "bench" / "analyze.py"
    sub = BENCH_KINDS[kind]
    params = {"kind": kind, "paths": paths, "reps": reps, "max_cores": max_cores, "seeds": seeds}

    def argv(d: Path) -> list[str]:
        a = [sys.executable, str(harness), sub, "--reps", str(reps), "--max-p", str(max_cores)]
        if sub == "weak":
            a += ["--n0", str(paths)]
        elif sub == "vr":
            a += ["--seeds", str(seeds), "--ns", "100000,1000000,10000000"]
        else:
            a += ["--n", str(paths)]
        return a

    async def post(job) -> None:
        import asyncio
        p = await asyncio.create_subprocess_exec(sys.executable, str(analyze), "--results", str(job.dir / "results"),
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        await p.communicate()
        tables = {}
        for f in sorted((job.dir / "results" / "summary").glob("*.csv")):
            with open(f) as fh:
                tables[f.stem] = list(csv.DictReader(fh))
        s = job.dir / "results" / "summary" / "summary.json"
        out = {"status": "ok", "task": "benchmark", "kind": kind, "params": params, "tables": tables,
               "headline": json.loads(s.read_text()) if s.exists() else {}}
        (job.dir / "result.json").write_text(json.dumps(out, indent=2))

    env = dict(os.environ, MCPAR_BIN=binary)
    job = manager().create("benchmark", argv, None, params, timeout_s=L.max_runtime_s, env=env, post=post)
    job.env["MCPAR_RESULTS"] = str(job.dir / "results")  # set before the job task first runs (no await yet)
    return {"job_id": job.job_id, "state": job.state, "mode": "async",
            "summary": f"Benchmark '{kind}' submitted as job {job.job_id}; poll get_job_status.", "params": params}


@mcp.tool()
def get_job_status(job_id: str) -> dict[str, Any]:
    """Status of a job: queued | running | done | failed | cancelled, with elapsed time and a progress estimate."""
    try:
        st = manager().status(job_id)
    except KeyError as e:
        raise ToolError(str(e.args[0]) + "; use list_jobs to see known jobs") from None
    st["summary"] = f"Job {job_id} is {st['state']}" + (f" ({st['error']})" if st["error"] else "") + \
                    f", elapsed {st['elapsed_s']:.1f} s."
    return st


@mcp.tool()
def get_job_result(job_id: str) -> dict[str, Any]:
    """Full result JSON of a finished job (price/VaR result or benchmark tables)."""
    try:
        st = manager().status(job_id)
    except KeyError as e:
        raise ToolError(str(e.args[0]) + "; use list_jobs to see known jobs") from None
    if st["state"] != "done":
        raise ToolError(f"job {job_id} is {st['state']}" + (f": {st['error']}" if st["error"] else "") +
                        "; results are available once the state is 'done'")
    res = manager().result(job_id) or {}
    res = dict(res)
    if "convergence" in res:
        res["convergence_points"] = len(res.pop("convergence"))
    res["job_id"] = job_id
    res["summary"] = summarize(res)
    return res


@mcp.tool()
async def cancel_job(job_id: str) -> dict[str, Any]:
    """Cancel a queued or running job (kills the whole mpirun process group)."""
    try:
        out = await manager().cancel(job_id)
    except KeyError as e:
        raise ToolError(str(e.args[0])) from None
    out["summary"] = f"Job {job_id}: " + ("cancelled." if out["cancelled"] else out["message"])
    return out


@mcp.tool()
def list_jobs(limit: int = 20) -> dict[str, Any]:
    """Most recent jobs first (id, kind, state, elapsed)."""
    if not 1 <= limit <= 200:
        raise ToolError("limit must be in [1, 200]")
    jobs = manager().list(limit)
    return {"jobs": jobs, "limits": manager().limits.as_dict(), "summary": f"{len(jobs)} job(s)."}


@mcp.tool()
def get_convergence(job_id: str) -> dict[str, Any]:
    """Error-vs-samples data (estimate and std error after k chunks) of a finished deterministic price job."""
    res = get_job_result(job_id)
    full = manager().result(job_id) or {}
    if full.get("task") != "price":
        raise ToolError("get_convergence only applies to price_option jobs")
    conv = full.get("convergence") or []
    if not conv:
        raise ToolError("no convergence data: run price_option with deterministic=True")
    ref = (full.get("reference") or {}).get("value")
    pts = [dict(c, abs_error=abs(c["estimate"] - ref) if ref is not None else None) for c in conv]
    return {"job_id": job_id, "reference": ref, "points": pts,
            "summary": f"{len(pts)} points from {pts[0]['paths']:.3g} to {pts[-1]['paths']:.3g} paths; "
                       f"std error falls from {pts[0]['std_error']:.3g} to {pts[-1]['std_error']:.3g} "
                       f"(~1/sqrt(N)). Final: {res.get('summary', '')}"}


def summarize(res: dict[str, Any]) -> str:
    if res.get("task") == "price":
        s = (f"Estimate {res['estimate']:.6f} ± {res['std_error']:.2g} (1 s.e.), 95% CI "
             f"[{res['ci95'][0]:.5f}, {res['ci95'][1]:.5f}] from {res.get('paths_used', 0):.3g} paths, seed "
             f"{res['reproducibility']['seed']}.")
        ref = res.get("reference")
        if ref:
            s += f" {ref['method']}: {ref['value']:.6f} (z = {ref['z_score']:.2f})."
        vr = res.get("variance_reduction", {})
        if vr.get("applied"):
            s += f" Variance reduction {'+'.join(vr['applied'])}: VRF {vr['vrf']:.1f}."
        p = res.get("parallel", {})
        s += f" {p.get('ranks')} ranks x {p.get('threads_per_rank')} threads, {res['timing']['total_s']:.3f} s."
        return s
    if res.get("task") == "var":
        s = (f"{res['confidence']:.0%} VaR {res['var']:.2f}, ES {res['es']:.2f} on a portfolio worth "
             f"{res['portfolio_value']:.2f} over {res['horizon']:.5f} y; VaR 95% CI [{res['ci95'][0]:.2f}, "
             f"{res['ci95'][1]:.2f}], quantisation bound {res['histogram']['quantization_bound']:.3g}.")
        if res.get("reference"):
            s += f" Analytic VaR {res['reference']['var']:.2f}."
        return s
    if res.get("task") == "benchmark":
        return f"Benchmark {res.get('kind')} finished: tables {', '.join(res.get('tables', {}))}."
    return "done"


# ----------------------------------------------------------------------------------------------
# Resource + prompts
# ----------------------------------------------------------------------------------------------
@mcp.resource("mcpar://benchmarks/latest", name="latest_benchmarks", mime_type="application/json",
              description="Summary tables of the latest committed benchmark campaign plus hardware context.")
def latest_benchmarks() -> str:
    res = Path(os.environ.get("MCPAR_RESULTS", REPO / "bench" / "results"))
    out: dict[str, Any] = {"results_dir": str(res), "tables": {}}
    for f in sorted((res / "summary").glob("*.csv")):
        with open(f) as fh:
            out["tables"][f.stem] = list(csv.DictReader(fh))
    for name in ("summary.json",):
        p = res / "summary" / name
        if p.exists():
            out["headline"] = json.loads(p.read_text())
    env = res / "env.json"
    if env.exists():
        e = json.loads(env.read_text())
        e.pop("lscpu", None)
        out["environment"] = e
    return json.dumps(out, indent=2)


@mcp.prompt()
def explain_result(job_id: str) -> str:
    """Explain a pricing / VaR result in plain language (price, std error, comparison with Black-Scholes)."""
    return (f"Call get_job_result with job_id={job_id!r}. Explain the result to a non-specialist in plain language: "
            "what the estimate means, what the standard error and 95% confidence interval say about its precision, "
            "how it compares with the closed-form reference (use the z-score: |z| < 2 is consistent), how much the "
            "variance-reduction techniques helped (VRF = equivalent multiple of plain paths), and how the run was "
            "parallelised (ranks x threads, wall time). Never quote the estimate without its uncertainty.")


@mcp.prompt()
def scaling_report(job_id: str = "latest") -> str:
    """Summarise a benchmark (speedup, efficiency, Karp-Flatt, best ranks x threads split)."""
    src = ("read the resource mcpar://benchmarks/latest" if job_id == "latest"
           else f"call get_job_result with job_id={job_id!r}")
    return (f"First {src}. Then write a short scaling report: a table of cores vs speedup and efficiency, the "
            "Karp-Flatt serial fraction trend (rising = growing overhead), which MPI-ranks x OpenMP-threads split "
            "was fastest at each core count and by how much, and caveats from the environment (physical cores vs "
            "SMT hardware threads, WSL2 timing noise, single NUMA node). Mention negative results honestly.")


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
