## 1. Problem

Monte Carlo (MC) estimates an expectation by averaging a function over many random samples. Its error
falls as σ/√N, so every extra digit of accuracy costs 100× more samples. Option pricing and Value at Risk (VaR)
are standard, embarrassingly parallel MC workloads that need 10⁸–10⁹ paths for tight error bars. The original
proposal asked for a hybrid **MPI (across processes) + OpenMP (across threads)** engine that prices a European
option, validates it against Black-Scholes, computes a portfolio VaR, and measures speedup and efficiency.

`mcpar` does all of that, and treats the project as a small piece of research with four questions:

| ID | Question | Hypothesis |
|----|----------|------------|
| RQ1 | On a fixed core budget, how does the MPI-ranks × OpenMP-threads split affect runtime? | A middle split beats all-MPI and all-OpenMP. |
| RQ2 | For equal wall time, do variance-reduction techniques beat brute-force sampling? | Antithetic + control variates cut error by a large factor at almost no cost. |
| RQ3 | Can results be bitwise reproducible regardless of process/thread count? | Counter-based RNG + fixed-order reduction → identical bits; per-thread `mt19937` cannot. |
| RQ4 | How do we compute a quantile (VaR) over billions of distributed samples without sorting? | A distributed fixed-bin histogram + refinement pass is within a small, controllable error of the exact quantile, at O(B) communication. |

## 2. Method

### 2.1 Model and payoffs

Single-asset Geometric Brownian Motion under the risk-neutral measure,
`S_T = S0·exp((r − σ²/2)T + σ√T·Z)`. Path-dependent options use `m` equal steps of `Δ = T/m`. Payoffs are
discounted by `e^{−rT}`:

* **European** call/put `max(±(S_T − K), 0)`; reference: Black-Scholes (`erfc`-based Φ).
* **Asian** arithmetic and geometric average over the `m` monitoring dates; reference for the geometric
  average: the discrete Kemna-Vorst closed form (ln G is normal with mean `ln S0 + (r−σ²/2)T(m+1)/(2m)` and
  variance `σ²T(m+1)(2m+1)/(6m²)`).
* **Down-and-out barrier call**, discretely monitored; reference: the continuous closed form at the
  Broadie-Glasserman-Kou shifted barrier `B·e^{−0.5826σ√Δ}` (approximate, labelled as such).

**VaR/ES** use a portfolio of M correlated GBM assets: `L = V0 − V_h`, correlated normals via Cholesky.
For one asset the loss quantile is lognormal and has a closed form, which gives an analytic check.

### 2.2 Random numbers: Philox4x32-10 keyed by path id

The RNG is the counter-based **Philox4x32-10** generator (Salmon et al., SC'11). Key = 64-bit seed. Counter =
`{lo32(path_id), hi32(path_id), block, stream}`. One call gives four 32-bit words → two uniforms in (0,1) →
two normals (Box-Muller by default; Wichura AS241 inverse-CDF selectable). **The numbers for path *i* depend only on
`(seed, i)`**, never on which rank or thread simulates it. The implementation passes all three Philox4x32-10
known-answer vectors from Random123's `kat_vectors` file. The naive baseline (`mt19937_64` per thread, seeded
`seed + rank·T + thread`) is kept for RQ3.

### 2.3 Decomposition: fixed-size chunks, static-cyclic over ranks, dynamic over threads

`N` paths are cut into chunks of `C` paths (default 65 536). Chunk *k* goes to rank `k mod P` (static, cyclic,
no communication during simulation, works for any `N` and `P`). Inside a rank, OpenMP threads take chunks with
`schedule(dynamic, 1)`. A chunk is simulated serially by one thread into its own **cache-line-padded
accumulator slot** (`alignas(64)`), so there is no false sharing and no locking.

```
 N paths ──► chunks 0 1 2 3 4 5 6 7 8 9 …          (C paths each, last may be short)
 rank r owns chunks r, r+P, r+2P, …                  (static cyclic: P = 2 below)
   rank 0: [0] [2] [4] [6] [8] …  ─► OpenMP threads pull chunks dynamically
   rank 1: [1] [3] [5] [7] [9] …       └─► each chunk → its own padded accumulator
 fast mode:          local fold ─► MPI_Reduce(custom MPI_Op over 9 doubles)
 deterministic mode: MPI_Gatherv(all chunk accumulators) ─► rank 0 folds in chunk-id order
```

### 2.4 Statistics and variance reduction

Each chunk accumulator holds a **Welford** (n, mean, M2) of individual payoffs and a **bivariate Welford**
(n, x̄, ȳ, M2x, M2y, Cxy) of i.i.d. *units*. Accumulators merge with Chan et al.'s parallel formula, so any
grouping gives the same moments up to rounding.

* **Antithetic variates:** a unit is the pair average `(f(Z)+f(−Z))/2`. The standard error is computed over
  pair averages, never over the 2N correlated payoffs (that mistake underestimates the error).
* **Control variates:** European uses `X = e^{−rT}S_T` with `E[X] = S0`. The arithmetic Asian uses the
  geometric-Asian payoff, whose expectation is known in closed form. Estimator `Ȳ − β̂(X̄ − E[X])`,
  `β̂ = Cov(X,Y)/Var(X)`, SE from `Var(Y)(1−ρ²)/n`.
* **VRF** = `(Var_plain/n_eval) / SE²`: the variance reduction at an equal number of payoff evaluations, with
  `Var_plain` measured in the same run.

### 2.5 Reductions

* **Fast mode:** each rank folds its chunks, then `MPI_Reduce` with a custom commutative `MPI_Op`
  (`MPI_Op_create`) over the 9-double accumulator (`MPI_Type_contiguous`). 72 bytes per rank.
* **Deterministic mode:** `MPI_Gatherv` sends every chunk accumulator (72 B × chunks; < 1.1 MB at 10⁹ paths)
  to rank 0, which folds them **in chunk-id order**. The floating-point operation sequence is then the same
  for every (P, T), which makes results bitwise identical. Prefixes of that fold give the convergence curve
  (error vs N) at no extra simulation cost.

Only the master thread calls MPI (`MPI_THREAD_FUNNELED`). Timings use `MPI_Wtime` after an `MPI_Barrier`
and report the **maximum over ranks** for each phase.

### 2.6 VaR without a global sort (RQ4)

1. **Pilot** (10⁵ paths, always folded in deterministic order): mean/std → histogram range `mean ± 8σ`
   (upper edge clamped at V0 for long-only books, the largest possible loss).
2. **Main pass:** each thread fills integer bin counts (B bins + under/overflow), summed across threads and then
   ranks with `MPI_Reduce(SUM)`. Counts are integers, so the sum is exact and order-free. Communication is
   `(B+2)·8` bytes per rank, **independent of N**.
3. **Refinement:** rank 0 finds the coarse bin that holds the α-quantile and broadcasts its edges. All ranks
   re-simulate *the same path ids* (possible only with a counter-based RNG) and histogram just that bin at B
   finer bins. The quantile is then known to one fine bin width (≈ coarse width / B).
4. **ES:** midpoints of the bins above VaR plus an exact per-chunk tail sum (losses above the histogram's top
   edge), folded deterministically.
5. **CI:** order-statistic normal approximation `±1.96·√(α(1−α)/n)/f(q)`, with the density f from the coarse bin.
6. **Exact reference** (N ≤ 10⁷): gather every loss, sort, take `L_(⌈αn⌉)`.

### 2.7 MCP interface

`mcp-server/server.py` (Python, official `mcp` SDK 2.x `MCPServer`, stdio) exposes 9 tools: `black_scholes`
(closed form + Greeks), `price_option`, `compute_var`, `run_benchmark`, `get_job_status`, `get_job_result`,
`cancel_job`, `list_jobs`, `get_convergence`. It also exposes a resource (`mcpar://benchmarks/latest`) and two
prompts. The engine runs via `asyncio.create_subprocess_exec` (never a shell) with argv built from validated,
typed values. Each job gets its own process group, so a timeout or cancel kills mpirun and all its ranks.
Runs ≤ 5·10⁷ paths return synchronously; larger runs return a `job_id`. Limits on ranks, threads, paths,
runtime and concurrent jobs are env-configurable and are enforced by rejection with an actionable message.
Every result carries its standard error, CI, seed and parameters, so a client cannot quote a bare price.
