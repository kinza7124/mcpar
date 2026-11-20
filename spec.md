# SPEC: `mcpar` — Reproducible Hybrid MPI + OpenMP Monte Carlo Engine for Option Pricing and Risk, with an MCP Interface

**Authors:** Kinza (23K-0842), Sanjna (23K-2022)
**Course:** Parallel & Distributed Computing, FAST NUCES Karachi (Sir Kashif)
**Status:** Spec v1 — ready for implementation

---

## 0. Instructions for Claude Code (read first)

1. Read this entire spec before writing code.
2. Implement **milestone by milestone** (Section 12), in order. Do not start a milestone until the previous one's acceptance criteria pass.
3. After each milestone: build, run the tests, and commit with message `M<k>: <summary>`.
4. Create a `CLAUDE.md` at the repo root with build/test/run commands and the conventions below. Keep it updated.
5. Never claim a result without running it. Benchmark numbers in any report must come from real runs stored under `bench/results/`.
6. If a requirement here is ambiguous or infeasible, choose the simplest correct option, record the decision in `docs/DECISIONS.md`, and continue.
7. Known test vectors in this spec (Philox KATs, Black-Scholes values) must be verified against an authoritative source (Random123 `kat_vectors`, a trusted BS calculator or `scipy`). If one disagrees with the implementation, investigate. Do not edit the test to match the code.

---

## 1. Project summary

`mcpar` is a C++20 Monte Carlo engine that prices options and estimates Value at Risk (VaR) using billions of simulated paths, parallelized with **MPI across processes and OpenMP across threads**. It is built as a **research project** answering four concrete questions (Section 2), and ships with a **CLI**, a **benchmark harness**, a **results dashboard**, and an **MCP server** so an LLM client (e.g. Claude) can price options and run benchmarks through natural language.

Original course scope (GBM European call/put, Black-Scholes validation, VaR, strong/weak scaling) is fully covered. Everything beyond it is research extension.

---

## 2. Research questions and hypotheses

| ID | Question | Hypothesis | Primary metric |
|----|----------|------------|----------------|
| **RQ1** | On a fixed core budget, how does the MPI-ranks × OpenMP-threads split affect runtime and efficiency? | Neither extreme (all-MPI or all-OpenMP) is best. A middle split (about one rank per NUMA domain or socket) wins, because all-MPI has more reduction/communication overhead and all-OpenMP suffers from memory/NUMA effects and thread-scheduling overhead. | Wall time, speedup, efficiency, Karp-Flatt serial fraction per configuration |
| **RQ2** | For equal wall-clock time, do variance-reduction techniques beat brute-force sampling? | Antithetic and control variates reduce error by a large factor at nearly no extra cost, so a smaller N with variance reduction matches or beats a much larger N without it. | Standard error vs. wall time (log-log), and variance-reduction factor (VRF) |
| **RQ3** | Can results be reproducible and statistically sound regardless of process/thread count? | A counter-based RNG (Philox) keyed by global path ID gives identical per-path randomness for any (P, T). With a fixed-order chunk reduction, the final estimate is **bitwise identical** across configurations. Per-thread seeded `mt19937` can't give that. | Bitwise equality of results across configs; stream-independence tests; CI coverage rate |
| **RQ4** | How should VaR (a distribution quantile) be computed over billions of distributed samples without sorting them all? | A distributed fixed-bin histogram with a refinement pass estimates VaR within a small, controllable error of the exact sorted quantile, at communication cost independent of N. | VaR error vs. exact (small N) and vs. high-N reference; bytes communicated |

Each RQ must have: an experiment script in `bench/`, raw CSV results, a plot in the dashboard, and a short written finding (including negative results) in `report/`.

---

## 3. Scope

### In scope
- GBM model (single asset) and correlated multi-asset GBM for portfolio VaR.
- Options: European call/put; Asian (arithmetic average, discrete monitoring; geometric as validation/control variate); down-and-out barrier call (stretch).
- Variance reduction: antithetic variates, control variates. Sobol QMC is a stretch.
- Parallelization: MPI + OpenMP hybrid, chunk-based decomposition.
- VaR and Expected Shortfall (CVaR) via distributed histogram.
- CLI, benchmark harness, dashboard, MCP server, Docker, tests, report.

### Non-goals
- American options (Longstaff-Schwartz), GPU, live market data, stochastic volatility (optional only if everything else is done).

---

## 4. Tech stack and constraints

- **Language:** C++20 (GCC 12+ or Clang 15+). No raw `new`/`delete`; use RAII, `std::vector`, `std::span`.
- **Build:** CMake ≥ 3.20. `find_package(MPI REQUIRED)`, `find_package(OpenMP REQUIRED)`.
- **Dependencies (via FetchContent or vendored):** `nlohmann/json`, `Catch2` (tests). Nothing else in the core.
- **MPI:** Open MPI or MPICH, MPI-3 features OK. Use `MPI_THREAD_FUNNELED` (only the main thread calls MPI).
- **MCP server:** Python 3.11+, official `mcp` Python SDK (FastMCP), stdio transport.
- **Platform:** Linux (Ubuntu 24.04) and WSL2. Provide a Dockerfile.
- **Warnings:** `-Wall -Wextra -Wpedantic`; no warnings allowed in core code.
- **Floating point:** `double` throughout. Do **not** use `-ffast-math` (it breaks reproducibility). `-O3 -march=native` is allowed for benchmarks, but the reproducibility tests use `-O2` without `-march=native` (record flags in results).

---

## 5. Repository layout

```
mcpar/
├── CLAUDE.md
├── README.md
├── spec.md                      # this file
├── CMakeLists.txt
├── Dockerfile
├── core/
│   ├── include/mcpar/
│   │   ├── rng_philox.hpp       # counter-based RNG
│   │   ├── rng_mt.hpp           # baseline: per-thread mt19937 (for RQ3 comparison)
│   │   ├── normal.hpp           # uniform->normal transforms
│   │   ├── stats.hpp            # Welford / bivariate accumulators + merge
│   │   ├── models.hpp           # GBM, correlated GBM
│   │   ├── payoffs.hpp          # European, Asian, barrier
│   │   ├── blackscholes.hpp     # closed forms (BS, geometric Asian)
│   │   ├── engine.hpp           # hybrid MPI+OpenMP driver
│   │   ├── var.hpp              # histogram quantile, ES
│   │   └── config.hpp           # JSON config/result structs
│   └── src/
├── cli/
│   └── main.cpp                 # `mcpricer`
├── tests/                       # Catch2 unit + MPI integration tests
├── bench/
│   ├── run_strong.sh
│   ├── run_weak.sh
│   ├── run_hybrid_grid.sh       # RQ1
│   ├── run_variance_reduction.py# RQ2
│   ├── run_reproducibility.sh   # RQ3
│   ├── run_var_study.py         # RQ4
│   ├── env_capture.sh           # records lscpu, numactl, mpirun --version, flags
│   └── results/                 # CSV + JSON, committed
├── mcp-server/
│   ├── server.py
│   ├── jobs.py
│   ├── pyproject.toml
│   └── tests/
├── dashboard/
│   └── index.html               # static, reads bench/results/*.csv
├── docs/DECISIONS.md
└── report/                      # paper-style write-up (Markdown or LaTeX)
```

---

## 6. Core design

### 6.1 Decomposition: fixed-size chunks (key design decision)

- Total paths `N` are divided into **chunks** of `chunk_size` paths (default `2^16 = 65536`). Chunk `k` covers global path IDs `[k·C, min((k+1)·C, N))`. The final chunk may be short.
- Chunks are assigned to MPI ranks **statically and cyclically**: rank `r` owns chunks `r, r+P, r+2P, …`. This balances load and needs no communication during simulation. It doesn't need `N` to be divisible by `P`.
- Within a rank, OpenMP threads process the rank's chunks with `#pragma omp parallel for schedule(dynamic, 1)`. Each chunk is processed entirely by one thread (serial inner loop, so it is vectorization-friendly and avoids false sharing).
- Each chunk produces one **accumulator** (Section 6.4), written to a cache-line-padded slot indexed by chunk ID.

### 6.2 RNG: Philox4x32-10 (counter-based)

- Implement **Philox4x32-10** (Salmon et al., Random123). Multipliers `0xD2511F53`, `0xCD9E8D57`; Weyl keys `0x9E3779B9`, `0xBB67AE85`; 10 rounds.
- **Key** = 64-bit user `seed` split into two `uint32`.
- **Counter** = `{lo32(path_id), hi32(path_id), block_index, stream_id}`, where `block_index` indexes a block of random numbers needed within one path (e.g. time steps) and `stream_id` distinguishes purposes (e.g. 0 = asset noise, 1 = auxiliary).
- One Philox call yields four `uint32` → two 53-bit uniforms in (0,1) (each built from two `uint32`, never exactly 0 or 1) → two standard normals (Box-Muller, or inverse-CDF using Wichura AS241 as an alternative; make this switchable, default Box-Muller).
- **Property required:** the random numbers for path `i` depend only on `(seed, i)`. They never depend on rank count, thread count, or scheduling.
- **KAT test:** verify Philox4x32-10 against the Random123 known-answer vectors. Examples to check: counter `{0,0,0,0}`, key `{0,0}` → `6627e8d5 e169c58d bc57ac4c 9b00dbd8`; counter `{ffffffff ×4}`, key `{ffffffff ×2}` → `408f276d 41c83b0e a20bc7c6 6d5451fd`. Confirm against the official `kat_vectors` file before trusting these.
- **Baseline for RQ3:** `rng_mt.hpp` provides per-thread `std::mt19937_64` seeded as `seed + rank·T + thread` (the naive approach from the original proposal). Selected via config `rng: "mt19937"`.

### 6.3 Models and payoffs

**GBM terminal price:** `S_T = S0 · exp((r − σ²/2)T + σ√T · Z)`.
**GBM path (for Asian/barrier), `m` equal steps, `Δ = T/m`:** `S_{j+1} = S_j · exp((r − σ²/2)Δ + σ√Δ · Z_j)`.

Payoffs (all discounted by `e^{−rT}`):
- European call/put: `max(±(S_T − K), 0)`.
- Asian arithmetic (discrete): `max(±(mean(S_1..S_m) − K), 0)`.
- Asian geometric (discrete): same with geometric mean. It has a closed form (see 6.6) and is used for validation and as a control variate for the arithmetic Asian.
- Down-and-out barrier call (stretch): payoff 0 if any monitored `S_j ≤ B`. Document the discrete-monitoring bias and optionally apply the Broadie-Glasserman-Kou barrier shift when validating against the continuous closed form.

### 6.4 Statistics accumulators

- **`Welford`**: `(n, mean, M2)` with `push(x)` and `merge(a, b)` (Chan et al. parallel formula).
- **`BiWelford`**: `(n, meanX, meanY, M2X, M2Y, CXY)` with `push` and `merge`, for control variates.
- Standard error = `sqrt(M2 / (n−1) / n)`.
- **Antithetic variates:** the i.i.d. unit is the **pair average** `(f(Z)+f(−Z))/2`. Statistics (and standard error) must be computed over pair averages, **not** over the 2N individual payoffs. Config `paths` counts total payoff evaluations (a pair = 2). Document this clearly.
- **Control variate:** for European, `X = e^{−rT}·S_T`, `E[X] = S0`. Estimator: `Ȳ − β̂(X̄ − E[X])` with `β̂ = Cov(X,Y)/Var(X)` computed from the merged `BiWelford`. The standard error uses the residual variance `Var(Y)(1 − ρ²)/n`. For arithmetic Asian use the geometric Asian as the control, with closed-form `E[X]`.
- Report the **variance-reduction factor** `VRF = Var_plain / Var_reduced` (estimated from the same run when possible).

### 6.5 Reduction modes

1. **Fast mode (default):** each rank merges its chunk accumulators (any order); ranks combine via `MPI_Reduce` / `MPI_Allreduce` using a **custom `MPI_Op`** over a packed accumulator struct (`MPI_Type_create_struct` or contiguous doubles, `MPI_Op_create` with `commute=true`). The result may differ in the last bits across configurations because floating-point addition is not associative.
2. **Deterministic mode (`deterministic: true`):** each rank sends its per-chunk accumulators (≈ 48 bytes × chunks; ~15k chunks for 10⁹ paths is under 1 MB) to rank 0 with `MPI_Gatherv`; rank 0 merges them in **chunk-ID order** with a fixed merge order (sequential left fold). The result must be **bitwise identical** for any `(P, T)` at the same `(N, seed, chunk_size, rng=philox, compiler flags)`.

### 6.6 Closed-form references (`blackscholes.hpp`)

- Black-Scholes European call/put (use `erfc`-based normal CDF).
- Geometric Asian (discrete monitoring) closed form (Kemna-Vorst style; derive from the lognormal distribution of the geometric mean, with moments computed for `m` discrete monitoring dates).
- Reference check values: `S0=100, K=100, r=0.05, σ=0.2, T=1` → call ≈ **10.4506**, put ≈ **5.5735**. Cross-check with `scipy`, which must be available in the dev/test environment.

### 6.7 VaR and Expected Shortfall

**Portfolio model:** `M` assets with weights `w`, initial values, drift `μ` (or `r`), volatilities `σ`, correlation matrix `ρ`. Correlated normals via **Cholesky** (compute once, broadcast from rank 0, or recompute per rank). Horizon `h` (days/years), confidence `α` (e.g. 0.95, 0.99). Loss `L = V0 − V_h`. Per-path `Z` vectors come from Philox using `block_index = asset index pair`.

**Quantile estimation (no global sort):**
1. **Pilot pass:** each rank simulates a small pilot (e.g. 10⁵ paths, deterministic by path ID); reduce to get min/max/mean/std of loss, and set histogram range to `[mean − 8·std, mean + 8·std]` (clamped to loss range); a fixed number of bins `B` (default 4096) plus underflow/overflow bins.
2. **Main pass:** each chunk fills a local histogram of counts; ranks `MPI_Reduce(SUM)` the count arrays (communication is `O(B)`, independent of `N`). Also accumulate sum of losses per bin for ES.
3. **Refinement pass (optional, default on):** locate the bin containing the `α`-quantile, re-simulate the same paths (same IDs, so identical numbers) and histogram only that bin's range at finer resolution. This works because of the counter-based RNG.
4. **Outputs:** `VaR_α`, `ES_α` (mean of losses beyond VaR, from bin sums), bin width (the quantization error bound), and a bootstrap-free CI for the quantile based on the order-statistic normal approximation `±z·sqrt(α(1−α)/n)/f(q)` (estimate density `f(q)` from histogram).
5. **Exact reference mode (small N only, ≤ 10⁷):** gather all losses to rank 0, sort, and take the exact quantile. Used only to validate the histogram method (RQ4).
6. **Analytical check:** for a single-asset GBM portfolio, the loss quantile has a closed form (lognormal). Test the estimator against it.

(Optional stretch: mergeable t-digest as an alternative sketch for RQ4 comparison.)

---

## 7. Config and result formats

### 7.1 Input (JSON, file path or stdin)

```json
{
  "task": "price",
  "model": { "type": "gbm", "s0": 100.0, "r": 0.05, "sigma": 0.2, "T": 1.0 },
  "option": { "type": "european", "style": "call", "strike": 100.0, "steps": 1, "barrier": null },
  "sim": {
    "paths": 1000000000,
    "seed": 42,
    "chunk_size": 65536,
    "rng": "philox",
    "normal": "box_muller",
    "variance_reduction": ["antithetic", "control_variate"],
    "deterministic": false
  },
  "var": null,
  "output": { "convergence_points": 20 }
}
```

For `"task": "var"`, supply `"var": { "assets": [...], "weights": [...], "correlation": [[...]], "horizon": 0.0039, "confidence": 0.99, "bins": 4096, "refine": true, "exact_reference": false }`.

Validate every field. Reject invalid input with a clear error, a nonzero exit code, and a JSON error object.

### 7.2 Output (JSON to stdout; logs go to stderr)

```json
{
  "status": "ok",
  "task": "price",
  "estimate": 10.4501,
  "std_error": 0.0000031,
  "ci95": [10.45009, 10.45011],
  "reference": { "method": "black_scholes", "value": 10.450584, "abs_error": 0.00048, "z_score": 1.1 },
  "variance_reduction": { "applied": ["antithetic","control_variate"], "vrf": 41.7 },
  "convergence": [ { "paths": 1000000, "estimate": 10.4499, "std_error": 0.00002 } ],
  "parallel": { "ranks": 8, "threads_per_rank": 4, "chunks": 15259, "chunk_size": 65536, "reduction": "fast" },
  "timing": { "total_s": 12.3, "simulate_s": 12.1, "reduce_s": 0.02, "setup_s": 0.1 },
  "reproducibility": { "seed": 42, "rng": "philox", "deterministic": false, "result_hash": "sha256:..." },
  "environment": { "mpi": "OpenMPI 4.1.x", "compiler": "g++ 13.x", "flags": "-O3" }
}
```

Timing rules: use `MPI_Wtime`, `MPI_Barrier` before starting the timer, and report the **maximum across ranks** for each phase. `convergence` is produced from running chunk-prefix accumulators, so it costs no extra simulation (use the first `k` chunks in chunk-ID order, in deterministic mode).

---

## 8. CLI

```
mpirun -np <P> ./build/cli/mcpricer --config config.json [--threads T] [--out result.json] [--quiet]
```

- `--threads` sets OpenMP threads per rank (also respects `OMP_NUM_THREADS`).
- Only rank 0 writes stdout/`--out`. Other ranks log to stderr only with `--verbose`.
- Exit codes: `0` ok, `2` invalid config, `3` runtime/MPI error.
- Runs without `mpirun` (singleton mode) must also work.

---

## 9. Benchmark methodology (all experiments)

- Run `bench/env_capture.sh` first: `lscpu`, `numactl --hardware` (if present), MPI version, compiler and flags, kernel, whether running under WSL2 or Docker. Save to `bench/results/env.json`.
- **Binding:** set `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, and MPI binding (e.g. `--bind-to core --map-by ppr:<ranks_per_node>:node:PE=<T>` for Open MPI). Document the exact flags used. Never oversubscribe cores in reported results. If oversubscription is used for exploration, label it clearly.
- Each configuration: **1 warm-up run (discarded) + at least 5 measured runs**; report mean, standard deviation, and min.
- **Speedup** = `T(1 rank, 1 thread) / T(P, T)` using the *same* binary and workload. Also report speedup against a separate plain serial implementation as a sanity check.
- **Efficiency** = speedup / (P·T). **Karp-Flatt serial fraction** `e = (1/S − 1/p)/(1 − 1/p)` for `p = P·T`.
- **Strong scaling:** fixed `N` (large enough that `T(1,1)` is ~30–120 s on the machine), cores `p ∈ {1,2,4,8,16,…up to available}`.
- **Weak scaling:** `N = N0 · p`, so the work per core is constant.
- **RQ1 grid:** for a fixed total core count `p`, all factorizations `P × T = p` (e.g. 16×1, 8×2, 4×4, 2×8, 1×16).
- **RQ2:** for each variance-reduction setting (none, antithetic, control, both) sweep `N` and record `(N, wall_time, std_error, |error vs BS|)`. Plot std_error vs. wall time on log-log axes with the `1/√N` reference slope, and a VRF table. Repeat across seeds (≥ 30) and report empirical **CI coverage** (should be ≈ 95%).
- **RQ3:** (a) Run the same `(N, seed)` under many `(P, T)` configs in deterministic mode and verify identical `result_hash`. (b) Show that fast mode differs only at the ~1e-12 relative level and quantify it. (c) Show that the `mt19937` baseline changes results with `(P, T)`. (d) Stream-independence checks: pairwise correlation between streams of different path ranges; a chi-square uniformity test; optionally run a PractRand/TestU01 battery if installable.
- **RQ4:** for sizes `N ∈ {10⁵ … 10⁷}` compare the histogram VaR (with/without refinement, several bin counts) with the exact sorted quantile and the analytical quantile. For large `N` compare against the analytical value. Record bytes communicated.
- Output every experiment as tidy CSV (one row per run) under `bench/results/<experiment>/`, with columns including `exp, P, T, N, rng, vr, det, rep, wall_s, estimate, std_error, abs_error, seed`.

---

## 10. MCP server (`mcp-server/`)

**Purpose:** let an LLM client run the engine in natural language. Python, FastMCP, stdio transport.

### 10.1 Behavior

- The server invokes `mpirun -np P ./mcpricer ...` via `asyncio.create_subprocess_exec` (**never** `shell=True`; arguments built from validated, typed values only; the binary path comes from env `MCPAR_BIN`).
- **Safety limits (env-configurable, with defaults):** `MCPAR_MAX_RANKS=8`, `MCPAR_MAX_THREADS=8`, `MCPAR_MAX_PATHS=5e9`, `MCPAR_MAX_RUNTIME_S=600`, `MCPAR_MAX_CONCURRENT_JOBS=2`. Requests over limits are rejected with a clear message, not truncated silently.
- **Sync vs async:** if `paths ≤ MCPAR_SYNC_PATHS` (default 5e7), run synchronously and return the result. Otherwise return a `job_id` immediately.
- Jobs are stored in `jobs/<job_id>/{config.json,result.json,stdout.log,stderr.log,status.json}`; the job runner enforces the timeout (kill the process group) and supports cancel.

### 10.2 Tools

| Tool | Inputs | Returns |
|------|--------|---------|
| `black_scholes` | `s0, strike, r, sigma, T, style` | Closed-form price and Greeks (delta, gamma, vega, theta, rho). Instant, no MPI. |
| `price_option` | model + option params, `paths, ranks, threads, seed, variance_reduction, deterministic` | Result JSON (Section 7.2), or `{job_id}` for large runs |
| `compute_var` | portfolio (assets, weights, correlation), `horizon, confidence, paths, ranks, threads` | VaR, ES, CI, timing, or `{job_id}` |
| `run_benchmark` | `kind: strong\|weak\|hybrid_grid\|variance_reduction`, params | `{job_id}` (always async) |
| `get_job_status` | `job_id` | `queued\|running\|done\|failed\|cancelled`, progress, elapsed |
| `get_job_result` | `job_id` | Result JSON or benchmark table |
| `cancel_job` | `job_id` | Confirmation |
| `list_jobs` | `limit` | Recent jobs |
| `get_convergence` | `job_id` | Error-vs-samples data from a finished price job |

Also expose the results dashboard data as an MCP **resource** (`mcpar://benchmarks/latest`) and add two **prompts**, e.g. `explain_result` (explain price, std error, and Black-Scholes comparison in plain language) and `scaling_report` (summarize a benchmark).

### 10.3 Output conventions

- Return concise structured JSON, plus a short human-readable `summary` string. Always include the parameters actually used, the seed, and the std error, so a client can't present a bare price without its uncertainty.
- Errors return `isError` with an actionable message (what was wrong, what the limit is).

### 10.4 Tests

- Unit tests with the engine binary mocked (fake subprocess) for validation, limits, job lifecycle, timeout, cancel.
- One integration test running a real small job (`paths = 1e6`, 2 ranks × 2 threads) and checking the result against Black-Scholes within `4 × std_error`.

---

## 11. Dashboard (`dashboard/`)

- Single static `index.html` (no build step), reads CSV/JSON from `bench/results/` (and tolerates an alternative path via query param).
- Charts (Plotly.js or Chart.js loaded from a CDN with a pinned version): strong-scaling speedup vs. ideal; efficiency; weak-scaling time; RQ1 heatmap (P × T → time); RQ2 error-vs-time log-log with `1/√N` guide; RQ3 reproducibility table (hash equality matrix); RQ4 VaR error vs. bins.
- **Visual style:** white / off-white background with a blue accent palette (e.g. background `#F7F8FA`, primary blue `#1F4FD8`, light blue `#DCE6FF`, text `#1A2233`). Clean typography, responsive, readable axis labels and units.
- Include an environment panel (CPU, cores, MPI, flags) loaded from `env.json` so results are always shown with their hardware context.

---

## 12. Milestones and acceptance criteria

**M0 — Scaffolding.** Repo layout, CMake building a hello-world MPI+OpenMP binary, `CLAUDE.md`, CI-style `make test` target, Dockerfile.
*Accept:* `mpirun -np 2 ./hello` prints each rank/thread; Docker image builds and runs it.

**M1 — Numerics foundation.** Philox, normal transforms, Welford/BiWelford with merge, Black-Scholes and geometric Asian closed forms.
*Accept:* Philox KATs pass; BS matches reference values to 1e-4 (and to `scipy` to 1e-9); `merge` of split data equals single-pass stats to 1e-12 relative; Box-Muller output passes mean≈0, var≈1, and a KS test at N = 10⁷.

**M2 — Serial/OpenMP European engine.** Chunked engine with OpenMP threads, single rank, antithetic and control variates, convergence output.
*Accept:* Price within `4·std_error` of BS across ≥ 20 seeds, with empirical CI coverage in [90%, 99%] (this catches the antithetic-standard-error mistake); thread count 1 vs 8 gives identical results in deterministic mode.

**M3 — Hybrid MPI.** Cyclic chunk distribution, custom `MPI_Op` reduction (fast mode) and gather-based deterministic mode, timing across ranks, CLI + JSON I/O.
*Accept:* deterministic mode gives identical `result_hash` for `(P,T) ∈ {(1,1),(2,1),(1,4),(2,2),(4,2)}` at the same `(N, seed)`; fast mode agrees to 1e-10 relative; works for `N` not divisible by `P` or the chunk size; singleton mode works.

**M4 — Asian (and optional barrier) payoffs.** Path simulation, geometric-Asian control variate, validation against the geometric closed form.
*Accept:* geometric Asian estimate within `4·std_error` of the closed form; arithmetic Asian with control variate shows VRF > 1 on a standard test case; unit tests for payoff edge cases (K=0, deep OTM, σ→0).

**M5 — VaR/ES.** Correlated GBM portfolio, histogram pass, refinement pass, exact reference mode, analytical check.
*Accept:* single-asset case matches the analytical VaR within the reported CI; histogram VaR vs. exact sorted quantile differs by less than one (refined) bin width at N = 10⁶; result identical across `(P,T)` in deterministic mode.

**M6 — Benchmark harness.** All scripts in `bench/`, env capture, CSV outputs, binding flags, repetition logic.
*Accept:* `bench/run_strong.sh` and `run_hybrid_grid.sh` complete on a small config and produce valid CSVs; a smoke target (`make bench-smoke`) runs in < 2 minutes.

**M7 — MCP server.** All tools, job manager, limits, tests, README with example client config (e.g. `claude_desktop_config.json` snippet) and sample prompts.
*Accept:* unit and integration tests pass; a 10⁹-path request returns a `job_id` quickly and the job completes or times out cleanly; limit violations are rejected with clear errors; a demo transcript is saved to `docs/demo.md`.

**M8 — Dashboard, full experiments, report.** Run all RQ experiments on the target machine, render the dashboard, write the report.
*Accept:* every RQ has a CSV, a plot, and a written finding (including where the hypothesis failed); all numbers in the report trace to files in `bench/results/`; README quick-start works from a clean clone in Docker.

---

## 13. Testing strategy

- **Unit (Catch2):** Philox KATs, normal transforms, accumulator merges, closed forms, payoffs, config validation.
- **Statistical:** CI coverage across seeds; z-scores vs. closed forms; stream correlation; uniformity.
- **MPI integration (run under `mpirun -np 1/2/4`):** reproducibility matrix, non-divisible `N`, tiny `N` (fewer chunks than ranks — some ranks have no work and must not hang or crash), rank-0-only output.
- **Negative tests:** invalid JSON, negative volatility, zero paths, `chunk_size = 0`, incompatible options.
- **Sanitizers:** a CI target with `-fsanitize=address,undefined` (run single-rank) and one with ThreadSanitizer for the OpenMP code (note: TSan with OpenMP may need `libomp` built with TSan support; if impractical, document the limitation in `DECISIONS.md`).

---

## 14. Docker and environment notes

- Base: `ubuntu:24.04`; install `build-essential cmake openmpi-bin libopenmpi-dev python3 python3-pip numactl`.
- Running Open MPI as root in a container needs `OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` (or create a non-root user, which is preferred).
- Containers/WSL2 may hide the NUMA topology and have noisy timing; record this in `env.json` and the report, and don't make NUMA claims for RQ1 beyond what the hardware can show.
- Provide `make docker-build` and `make docker-test`.

---

## 15. Definition of done

- All milestones M0–M8 accepted; `make test` green; benchmark results and environment committed.
- README quick start: build, run one pricing from the CLI, run the MCP server, open the dashboard.
- Report contains: problem, method, RQ results with plots, threats to validity (hardware limits, WSL2/Docker noise, discrete-monitoring bias, quantization error of the histogram), and conclusions.
- A 2–3 minute demo script: (1) price via CLI vs. Black-Scholes; (2) same via natural language through the MCP client; (3) change the rank/thread split and show the reproducible hash; (4) show the dashboard.

---

## 16. Open decisions (resolve early, log in `docs/DECISIONS.md`)

1. Normal transform default (Box-Muller vs. inverse CDF), based on speed and tail accuracy.
2. Default `chunk_size` — tune using a quick sweep (affects load balance vs. per-chunk overhead).
3. Whether to include Sobol QMC (RQ2 stretch) or t-digest (RQ4 stretch), depending on the schedule.
4. How the report is written (Markdown vs. LaTeX/IEEE format) — match what the course requires.
