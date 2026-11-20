# mcpar: Reproducible Hybrid MPI + OpenMP Monte Carlo for Option Pricing and Value at Risk

**Kinza (23K-0842)**, Parallel & Distributed Computing, FAST NUCES Karachi, supervised by Sir Kashif
*All numbers in this report come from runs stored in `bench/results/` (raw CSV per run; summaries in
`bench/results/summary/`). Hardware: Intel i5-1135G7, 4 cores / 8 SMT threads, WSL2.*

## Abstract

We built `mcpar`, a C++20 Monte Carlo engine parallelised with MPI across processes and OpenMP across threads.
It prices European, Asian and barrier options and computes portfolio VaR/ES over up to 10⁹ paths, and an MCP
server lets an LLM client drive it in natural language. Paths are split into fixed-size chunks, distributed
statically and cyclically over ranks and dynamically over threads, and each chunk owns a padded accumulator.
A counter-based Philox4x32-10 RNG keyed by path id, combined with an ordered fold of chunk accumulators,
makes every result **bitwise identical across all 9 tested ranks × threads configurations**. A naive
per-thread Mersenne Twister gives 9 different answers. A 10⁹-path price runs in 21 s on 4 cores (3.1×, 77%
efficiency) and 12.7 s with SMT (5.2×). A control experiment with independent serial processes shows that
the efficiency loss comes from the hardware (each of 4 concurrent processes slows down 1.42×), not from the
engine. Antithetic + control variates beat brute force by **50×** at equal wall time
(European) and **~1 900×** (arithmetic Asian), more than all the parallelism combined. A distributed
histogram with one refinement pass computes VaR within one refined bin (4·10⁻⁷ relative) of an exact sort
while sending 33 KB per rank regardless of N. The hypothesis that a middle MPI/OpenMP split wins (RQ1) is
**not supported** on this single-socket, single-NUMA machine: no pairwise difference is statistically
significant.

**Contents:** 1 Problem · 2 Method · 3 Validation · 4 Setup · 5 Results (strong, weak, RQ1, chunk size, RQ2, RQ3,
RQ4) · 6 Threats to validity · 7 Conclusions · 8 Reproducing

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

## 3. Validation

All of these are automated and pass (`make test`, `make test-mcp`, `make sanitize`):

| Check | Result | Source |
|---|---|---|
| Philox4x32-10 vs Random123 known-answer vectors (3 vectors) | exact match | `tests/test_numerics.cpp` |
| Black-Scholes vs reference (10.4506 / 5.5735) and vs `scipy` (8 cases) | < 1e-9 | `tests/gen_scipy_refs.py` |
| Inverse-normal AS241 vs `scipy.stats.norm.ppf` (11 points, p = 1e-12 … 1−1e-6) | < 1e-13 relative | same |
| Geometric-Asian closed form vs `scipy` numerical integration | < 1e-9 | same |
| Welford/BiWelford merge vs single pass (2, 7, 1000 parts) | < 1e-12 relative | `test_numerics` |
| Box-Muller on Philox, N = 10⁷: mean, variance, KS test | pass (KS at α = 0.001) | `test_numerics` |
| European price within 4 s.e. of BS, 20 seeds × 4 VR settings; coverage ≥ 17/20 | pass | `test_engine` |
| Geometric Asian within 4 s.e. of closed form; arithmetic-Asian CV VRF > 1 | pass | `test_engine` |
| Deterministic mode: hash identical for (P,T) ∈ {1×1, 2×1, 1×4, 2×2, 4×2}, European, Asian and VaR, N not divisible by P or C | pass | `tests/mpi_integration.py` |
| Fast vs deterministic | ≤ 1.7e-16 relative | same |
| Tiny N (fewer chunks than ranks), singleton mode, rank-0-only output, exit codes 2/3 | pass | same |
| Single-asset VaR: analytic value inside reported CI; histogram vs exact sort < 1 refined bin | pass | `test_engine` |
| Address/UB sanitizers on the unit suites | clean | `make sanitize` |
| MCP: 21 unit tests (mocked engine) + real-engine integration (10⁶ paths, 2×2, within 4 s.e. of BS) | pass | `mcp-server/tests/` |

**Investigated anomaly (kept, not hidden).** The example config (10⁷ paths, antithetic + CV, seed 42)
lands at z = −3.9 against Black-Scholes. 300 further seeds gave a mean z of −0.02, a reported-SE /
empirical-SD ratio of 0.96–1.03, and 94–96% coverage. It is a tail draw, not a bias
(`docs/DECISIONS.md` D17). The RQ2 campaign below gives independent confirmation: 30 seeds per setting,
coverage 90–100%.

## 4. Experimental setup

| | |
|---|---|
| CPU | Intel Core i5-1135G7 (Tiger Lake laptop), **4 physical cores, 2-way SMT = 8 hardware threads**, 1 socket, **1 NUMA node** |
| Memory available to WSL | 5.7 GiB |
| OS | Ubuntu 24.04.2 under **WSL2** (kernel 6.18.58.1-microsoft-standard-WSL2) on Windows 10 |
| MPI / compiler | Open MPI 4.1.6, g++ 13.3.0 |
| Flags | benchmarks `-O3 -march=native` (`build-native/`); reproducibility `-O2` (`build/`); never `-ffast-math` |
| Binding | p ≤ 4: `--bind-to core --map-by ppr:P:node:PE=T`, `OMP_PROC_BIND=close OMP_PLACES=cores`; p = 8: `--use-hwthread-cpus --bind-to hwthread`, `OMP_PLACES=threads` (**SMT**, labelled) |
| Protocol | 1 warm-up (discarded) + 5 measured runs per configuration; mean, sd and min reported; timings are `MPI_Wtime`, max over ranks |
| Workload | European call S0 = K = 100, r = 5%, σ = 20%, T = 1, no variance reduction, fast reduction, C = 65 536 |

Full machine description: `bench/results/env.json`. Raw rows: `bench/results/<experiment>/*.csv`.
Summaries: `bench/results/summary/`.

## 5. Results

### 5.1 Strong scaling (N = 10⁹)

Source: `bench/results/summary/strong_summary.csv`.

| P × T | p | mean (s) | sd (s) | min (s) | speedup | efficiency | Karp-Flatt e |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 × 1 | 1 | 65.46 | 4.78 | 63.09 | 1.00 | 1.00 | — |
| 2 × 1 | 2 | 38.37 | 4.95 | 31.68 | 1.71 | 0.85 | 0.172 |
| 1 × 2 | 2 | 39.71 | 3.98 | 36.44 | 1.65 | 0.82 | 0.213 |
| 4 × 1 | 4 | 21.78 | 0.28 | 21.40 | 3.01 | 0.75 | 0.110 |
| 2 × 2 | 4 | 21.40 | 0.42 | 21.04 | 3.06 | 0.76 | 0.103 |
| 1 × 4 | 4 | 21.17 | 0.25 | 20.88 | 3.09 | 0.77 | 0.098 |
| 8 × 1 (SMT) | 8 | 13.24 | 0.11 | 13.12 | 4.94 | 0.62 | 0.088 |
| 4 × 2 (SMT) | 8 | 13.26 | 0.23 | 12.95 | 4.94 | 0.62 | 0.089 |
| 1 × 8 (SMT) | 8 | 12.69 | 0.67 | 11.53 | **5.16** | 0.64 | 0.079 |

**Plain serial baseline** (`mcserial`: one loop, no chunks/OpenMP/MPI; `bench/results/serial/serial.csv`):
2·10⁸ paths in 10.72 ± 0.11 s, i.e. 53.6 s scaled to 10⁹. The engine at 1×1 is **1.22× slower** than this
loop (re-measured at 1.30× with 10⁸ paths in the control experiment). We attribute the extra cost to the
per-path bookkeeping a bare loop skips: a bivariate Welford for the control variate and a second Welford for
the VRF baseline, kept even with no variance reduction. We did not isolate it further. Against the plain
serial code, the best configuration is **4.2× faster**.

**Interpretation.**
* Speedup is sub-linear on physical cores (3.1× on 4), **but the Karp-Flatt fraction *decreases* with p**
  (0.21 → 0.10 → 0.08). A serial section or growing communication would make e flat or rising, so the loss
  must come from somewhere else. **Control experiment** (`bench/logic_checks.py`,
  `bench/results/logic_checks/logic_checks.json`): we ran 1, 2 and 4 *independent* copies of the plain serial
  pricer at once, one per physical core, with no MPI, no OpenMP and no communication. Each copy slowed down
  **1.14×** with 2 running and **1.42×** with 4. Hardware contention alone (most likely the all-core
  clock/power limit of this laptop CPU) therefore caps efficiency at ≈ 0.88 (p = 2) and ≈ 0.70 (p = 4). The
  engine reached 0.82–0.85 and 0.75–0.77, at or above those ceilings, so **its own parallel overhead is
  indistinguishable from zero**. The reduction is negligible too: `reduce_s` ≤ 0.24 s out of 21 s, mostly the
  wait for the slowest rank.
* The p = 2 runs are **bimodal** (36–37 s vs 43–45 s, alternating; see the raw CSV). That is laptop
  power-state switching, and it is why the sd at p = 2 is ~5 s.
* SMT adds about 60% over 4 cores (21.2 s → 12.7 s). The workload is compute-bound (Philox + `log`/`sqrt`/
  `sincos`/`exp`), so a second hardware thread per core fills pipeline bubbles. 8 SMT threads are not 8 cores.

### 5.2 Weak scaling (N = 2.5·10⁸ · p)

Source: `bench/results/summary/weak_summary.csv`.

| P × T | p | N | mean (s) | sd (s) | weak efficiency T(1)/T(p) |
|---|---:|---:|---:|---:|---:|
| 1 × 1 | 1 | 2.5e8 | 15.66 | 0.13 | 1.00 |
| 2 × 1 | 2 | 5e8 | 20.06 | 1.97 | 0.78 |
| 1 × 2 | 2 | 5e8 | 20.11 | 2.77 | 0.78 |
| 4 × 1 | 4 | 1e9 | 21.69 | 0.87 | 0.72 |
| 1 × 4 | 4 | 1e9 | 21.86 | 0.55 | 0.72 |
| 8 × 1 (SMT) | 8 | 2e9 | 27.90 | 0.20 | 0.56 |
| 1 × 8 (SMT) | 8 | 2e9 | 27.17 | 1.46 | 0.58 |

The biggest step in weak efficiency is from 1 to 2 cores (1.00 → 0.78). From 2 to 4 cores it barely moves
(0.78 → 0.72). Communication cannot explain that shape: it is 72 bytes per rank in fast mode. A drop in
sustained clock once more than one core is active can. Pure MPI and pure OpenMP are indistinguishable at
every p. Past 4, the drop to 0.56–0.58 is the SMT effect: two threads share one core.

### 5.3 RQ1: ranks × threads split on a fixed core budget (N = 10⁹)

Source: `bench/results/summary/hybrid_summary.csv` (speedup relative to T(1,1) of §5.1).

| budget | P × T | mean (s) | sd (s) | min (s) | speedup |
|---|---|---:|---:|---:|---:|
| p = 4 | 4 × 1 | 20.63 | 1.30 | 19.59 | 3.17 |
| p = 4 | **2 × 2** | **19.55** | **0.16** | 19.33 | **3.35** |
| p = 4 | 1 × 4 | 20.66 | 0.79 | 19.49 | 3.17 |
| p = 8 | 8 × 1 | 14.49 | 0.47 | 14.25 | 4.52 |
| p = 8 | 4 × 2 | 14.31 | 0.13 | 14.11 | 4.57 |
| p = 8 | 2 × 4 | 14.81 | 0.63 | 14.10 | 4.42 |
| p = 8 | **1 × 8** | **14.23** | **0.10** | 14.13 | **4.60** |

**Finding: the hypothesis is not supported on this hardware. This is a negative result.** At p = 4 the
middle split (2×2) has the lowest mean (5% faster) and by far the lowest variance. But the *minimum* times of
all three splits are within 1.4% (19.33–19.59 s), and the mean gap comes from a few slow outlier runs of
the extreme splits. At p = 8 all four splits are within 4% and the minima within 1%. **Significance:** Welch
t-tests over all 9 within-budget pairs (`logic_checks.json`) find no difference after Bonferroni correction.
The smallest p-value, 0.034 for 1×4 vs 2×2, becomes 0.30 when corrected. "2×2 is fastest" is therefore not a
supported claim. Both mechanisms the
hypothesis relies on are absent here. All-MPI pays only 72 bytes per rank to reduce, plus
negligible startup at this N. All-OpenMP suffers no NUMA penalty because there is **one NUMA node** and the
working set is a few KB per thread (the kernel is compute-bound and streams nothing from memory). The spec
anticipated this: no NUMA claims beyond what the hardware can show. To test RQ1 properly you need a
multi-socket node, where 1 rank per socket can avoid remote memory traffic.

A second caveat: the same configurations measured in §5.1 and §5.3 differ by up to 8% (e.g. 1×4: 21.17 s vs
20.66 s; 4×1: 21.78 s vs 20.63 s), with runs taken ~40 minutes apart. Between-campaign drift (thermal state,
background Windows activity) is as large as the between-split differences. That is the main threat to any
RQ1 conclusion on a laptop.

### 5.4 Chunk size (N = 2·10⁸, 2 × 2)

Source: `bench/results/summary/chunk_summary.csv`. Wall time is flat at 3.99–4.08 s for every chunk size
from 1 024 to 1 048 576, in both modes (all within ~1 sd). Deterministic mode's gather grows from 14 KB
(C = 2²⁰) to 14 MB (C = 1 024) without a measurable cost. **Default kept at C = 65 536** (spec open decision 2):
it gives ≥ 30 chunks per thread at the smallest benchmark sizes (good dynamic load balance), and its
deterministic-mode gather stays under 1.1 MB even at 10⁹ paths.

### 5.5 RQ2: variance reduction vs brute force

Source: `bench/results/summary/vr_summary.csv` (30 seeds per point, 1 × 4, European; 10 seeds, Asian).
*Gain* = `(σ̂²·t)_none / (σ̂²·t)_technique` at the same N: the factor of wall time saved for equal error.

**European call** (N = 10⁸, 30 seeds):

| technique | mean s.e. | wall (s) | VRF (equal evaluations) | time-adjusted gain | 95% CI coverage |
|---|---:|---:|---:|---:|---:|
| none | 1.47e-3 | 1.90 | 1.0 | 1.0 | 90% |
| antithetic | 1.04e-3 | 1.08 | 2.0 | 3.5 | 93% |
| control variate | 5.61e-4 | 1.90 | 6.9 | 6.9 | 97% |
| antithetic + control | **2.75e-4** | 1.09 | **28.7** | **50.1** | 93% |

**Arithmetic Asian call, 12 dates** (N = 10⁷, 10 seeds): the geometric-Asian control variate gives
**VRF ≈ 1 290**, a time-adjusted gain of 1 330×. Antithetic + CV: VRF 1 186, gain 1 900×.

**Finding: the hypothesis is confirmed, by a wide margin.**
* With antithetic + CV, 10⁶ paths (s.e. 2.75e-3) match the accuracy of about 3·10⁷ plain paths. At equal
  wall time the combination is worth **50×** brute force for the European call and **~1 900×** for the Asian.
* Antithetic halves the variance (VRF 2.0) but saves **3.5×** in time. Each pair costs one Philox call and one
  Box-Muller transform for two payoffs (D5), so antithetic paths are cheaper than independent ones.
  That is why the VRF and the time-adjusted gain differ.
* The control variate is a pure win: the extra BiWelford update costs nothing measurable, so gain = VRF.
* Every curve in the dashboard's log-log error-vs-time plot has slope −½ (σ ∝ 1/√N). Variance reduction
  shifts the line down; it does not change the convergence rate.
* **Error bars are honest.** Coverage across 30 seeds ranges over 90–100% for every (technique, N) cell,
  and the empirical sd of the estimates matches the mean reported s.e. (e.g. 2.75e-4 vs 3.12e-4 at 10⁸ with
  antithetic + CV). With 30 seeds the coverage itself has ±4% binomial noise, so 90% is consistent with 95%.

### 5.6 RQ3: reproducibility

Source: `bench/results/summary/repro_summary.csv`, `bench/results/reproducibility/stream_tests.json`
(-O2 build, N = 10⁸, seed 2024; Philox runs use antithetic + CV).

| mode | configurations | distinct result hashes | max relative deviation from 1×1 deterministic |
|---|---:|---:|---:|
| Philox, deterministic (ordered gather) | 9 | **1** | **0 (bitwise identical)** |
| Philox, fast (`MPI_Reduce`, custom op) | 9 | 4 | 2.0e-14 |
| `mt19937_64` per thread (naive) | 9 | **9** | 1.1e-4 (1.27 standard errors) |

The 9 configurations are 1×1, 1×2, 1×4, 2×1, 2×2, 4×1, 2×4, 4×2 and 8×1.

* **Deterministic mode delivers bitwise reproducibility.** All 9 configurations print
  `10.45073482518301` and hash `sha256:49ffe59a…`.
* **Fast mode depends on P only, never on T.** All three 1-rank configurations are bitwise equal to the
  deterministic result. 2×1, 2×2 and 2×4 share one hash, 4×1 and 4×2 another, and 8×1 a third. The reason is
  structural: OpenMP threads write per-chunk slots, folded in local chunk order, so the thread count never
  changes the arithmetic. Only the shape of the MPI reduction tree does. The deviation, 2·10⁻¹⁴ relative,
  is 10⁻¹⁰ of a standard error and statistically irrelevant.
* **The naive `mt19937` design is statistically valid but not reproducible.** Each configuration gives a
  different answer, and they spread over 1.27 standard errors. Even 1×2 and 2×1 differ, though they use
  the same two seeds (2024, 2025), because dynamic scheduling hands the generators different chunks. A
  result that changes when you add a core cannot be audited.
* **Stream independence (Philox, 4·10⁶ uniforms per stream): 9/9 tests pass.** Tests: correlation between
  path ranges [0, N) and [2³², 2³²+N) and between adjacent ranges, adjacent seeds, and two blocks of the same
  paths (all |r| < 4/√n). Also lag-1 autocorrelation, 1 000-bin χ² uniformity on two ranges, a 32×32
  serial-pair χ², and KS vs U(0,1). PractRand/TestU01 were not run because they cannot be installed offline.
  Philox4x32-10 is reported to pass TestU01 BigCrush (Salmon et al. 2011).

### 5.7 RQ4: VaR without a global sort

Source: `bench/results/summary/var_summary.csv`. Workload: single asset (1 000 units at S0 = 100, μ = 7%,
σ = 25%), 10-day horizon, α = 0.99, 2 × 2, deterministic mode. 10 seeds per cell. The exact sorted quantile
is computed in the same run, and the analytic lognormal VaR is **10 802.50**.

| N | bins B | refine | quantisation bound | mean \|VaR − exact\| | max error (bins) | mean \|VaR − analytic\| | CI half-width | analytic inside CI | bytes sent (all ranks) |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 10⁶ | 64 | no | 1 250 | 40.8 | 0.05 | 44.7 | 25.7 | **0 / 10** | 2.1 KB |
| 10⁶ | 64 | yes | 19.5 | 0.49 | 0.06 | 11.0 | 25.7 | 10 / 10 | 4.0 KB |
| 10⁶ | 4096 | no | 19.5 | 0.49 | 0.06 | 11.0 | 32.5 | 10 / 10 | 67 KB |
| 10⁶ | 4096 | yes | 0.0048 | **0.0022** | 0.95 | 11.1 | 32.5 | 10 / 10 | 133 KB |
| 10⁷ | 64 | no | 1 250 | 41.4 | 0.04 | 41.9 | 8.1 | **0 / 10** | 9.7 KB |
| 10⁷ | 256 | no | 312.5 | 5.96 | 0.02 | 6.4 | 10.3 | 10 / 10 | 13 KB |
| 10⁷ | 4096 | no | 19.5 | 0.12 | 0.01 | 2.6 | 10.1 | 10 / 10 | 74 KB |
| 10⁷ | 4096 | yes | 0.0048 | **0.0019** | 0.92 | 2.7 | 10.1 | 10 / 10 | 148 KB |
| 10⁸ (fast, 1×4 / 2×2 / 4×1) | 4096 | yes | 0.0047 | — | — | 1.04 | 3.27 | 3 / 3 | 66 / 132 / 263 KB |
| 10⁹ (fast, 1×4 / 2×2 / 4×1) | 4096 | yes | 0.0047 | — | — | **0.73** | 1.03 | 3 / 3 | 66 / 132 / 263 KB |

(Full grid with B ∈ {64, 256, 1024, 4096} and N = 10⁵ in the CSV and dashboard.)

**Finding: the hypothesis is confirmed, with one important qualification.**
* **With the refinement pass, histogram VaR is within one refined bin of the exact sorted quantile in every
  run.** The worst case over all 120 refined runs is 0.98 fine bins, i.e. **0.0047 currency units on a VaR of
  10 800 (4·10⁻⁷ relative)**. ES matches the exact tail mean to 0.015 at N = 10⁷.
* **Without refinement, coarse bins can be wrong in a way the reported CI does not reveal.** At B = 64 the
  quantisation error (≈ 41) is larger than the sampling CI (8–26), so the analytic value falls outside the CI
  in **10 of 10** seeds at N ≥ 10⁶. The quantisation error is fixed (the bin width) while the CI shrinks as
  1/√N, so for a fixed B coarse-only VaR gets *worse* relative to its error bar as N grows. Two rules follow:
  the bin width must be well below the CI half-width (B = 4096 suffices up to 10⁷ here), and refinement makes
  that hold at any N for one extra pass.
* **Communication is independent of N.** Each pass sends `(B+2)·8 = 32.8 KB` of integer counts per rank.
  Fast-mode runs send exactly the same bytes at 10⁸ and 10⁹ paths, and the total grows only with P. The
  small growth with N in deterministic mode is the per-chunk tail accumulators (56 B per chunk). Gathering
  and sorting instead would move **8·N bytes: 8 GB at 10⁹ paths**, beyond this machine's 5.7 GiB.
* **Sampling error, not the method, dominates at large N.** At 10⁹ paths the estimate is 0.73 from the
  analytic VaR with a 95% half-width of 1.03, and all P×T splits agree.
* **Cost:** refinement re-simulates every path (counter-based RNG). At 10⁹ paths VaR takes 46–49 s on 4 cores,
  about twice the 21 s of a one-pass European price, as expected for two passes.

## 6. Threats to validity

* **Hardware.** One laptop CPU: 4 cores, SMT, one socket, one NUMA node, turbo boost. Speedups are measured
  against a 1-core run at a higher clock than the all-core runs, which understates scalability. The falling
  Karp-Flatt fraction is consistent with this. RQ1 cannot observe NUMA or inter-node effects.
* **WSL2 + Windows noise.** Timing noise is up to ~5 s at p = 2 (bimodal power states), and there is up to
  8% drift between campaigns run ~40 min apart. Mitigations: warm-up + 5 runs, min reported alongside mean,
  binding. The first campaign attempt was stopped by host memory pressure and resumed. Completed
  configurations were kept and the rest re-run, so the experiments were not all run back-to-back.
* **SMT ≠ cores.** p = 8 uses 8 hardware threads on 4 cores. Those points are labelled SMT throughout.
* **Discrete-monitoring bias.** The barrier reference is the continuous formula with the BGK shift. It is an
  approximation, so only agreement within 4 s.e. + 0.5% is tested.
* **Histogram quantisation.** Bounded by the reported bin width (`quantization_bound`). Coarse-only results
  can be outside their CI (§5.7). ES uses bin midpoints (error ≤ ½ bin) plus an exact tail sum.
* **RNG quality.** Our own stream tests are basic. PractRand/TestU01 were not run here; we rely on the
  published BigCrush results for Philox4x32-10 plus the KAT match.
* **Statistical tests themselves have false positives.** Coverage over 30 seeds has about ±4% binomial noise.
  The seed-42 z = −3.9 example shows a single tail draw is possible.

## 7. Conclusions

1. **The hybrid MPI + OpenMP engine adds no measurable parallel overhead on this machine.** 10⁹-path option
   prices take about 21 s on 4 cores (3.1×) and 12.7 s with SMT (5.2×). The control experiment shows that
   independent serial processes lose the same efficiency (1.42× slowdown at 4 cores), so the shortfall from
   linear is a hardware ceiling, not an engine cost. The answers are validated against closed forms and the
   error bars are honest (coverage 90–100%).
2. **RQ1 (negative):** on a single-socket, single-NUMA laptop we found no statistically significant effect
   of the MPI/OpenMP split. All splits are within 1–6% and no Welch test survives Bonferroni correction.
   This shows no effect *on this machine*; it does not show that the split never matters. The hypothesised
   advantage needs a NUMA or multi-node machine to test.
3. **RQ2 (confirmed, strongly):** antithetic + control variates is worth **50×** brute force at equal wall
   time for a European call. For an arithmetic Asian with the geometric control the gain is **~1 900×**.
   Variance reduction is the cheapest "speedup" in the project, larger than all parallelism combined.
4. **RQ3 (confirmed, within its scope):** Philox keyed by path id plus an ordered chunk fold gives **bitwise
   identical results across 9 (P, T) configurations** for the same binary, compiler flags and machine. Other
   compilers, flags or libm versions were not tested. Fast mode differs by ≤ 2·10⁻¹⁴, depends only on P, and never on T. The
   naive per-thread `mt19937` scheme gives 9 different answers spread over 1.3 standard errors.
5. **RQ4 (confirmed, with a caveat):** a distributed histogram plus one refinement pass gives VaR within one
   refined bin (≤ 4·10⁻⁷ relative) of an exact sort. It moves 33 KB per rank per pass whatever N is, versus 8 GB to gather
   10⁹ losses. Coarse histograms alone can understate their own error.
6. **MCP interface.** An LLM client can price options, compute VaR and run benchmarks in natural language
   through 9 tools with enforced limits, async jobs and cancellation. Every number comes back with its
   uncertainty (`docs/demo.md`).

## 8. Reproducing this report

```bash
make build native && make test && make test-mcp     # build + verify
bench/run_all.sh                                    # full campaign (~70 min; bench/run_resume.sh to resume)
python3 bench/analyze.py                            # bench/results/summary/*
python3 -m http.server 8000                         # http://localhost:8000/dashboard/
```

## References

1. F. Black, M. Scholes, "The Pricing of Options and Corporate Liabilities", *J. Political Economy* 81(3), 1973.
2. P. Boyle, "Options: A Monte Carlo Approach", *J. Financial Economics* 4(3), 1977.
3. J. Salmon, M. Moraes, R. Dror, D. Shaw, "Parallel Random Numbers: As Easy as 1, 2, 3", *SC'11*, 2011.
4. M. Wichura, "Algorithm AS 241: The Percentage Points of the Normal Distribution", *Applied Statistics* 37(3), 1988.
5. T. Chan, G. Golub, R. LeVeque, "Updating Formulae and a Pairwise Algorithm for Computing Sample Variances", 1979.
6. A. Kemna, A. Vorst, "A Pricing Method for Options Based on Average Asset Values", *J. Banking & Finance* 14, 1990.
7. M. Broadie, P. Glasserman, S. Kou, "A Continuity Correction for Discrete Barrier Options", *Math. Finance* 7(4), 1997.
8. P. L'Ecuyer, D. Munger, B. Oreshkin, R. Simard, "Random Numbers for Parallel Computers", *Math. Comput. Simul.* 135, 2017.
9. R. Rabenseifner, G. Hager, G. Jost, "Hybrid MPI/OpenMP Parallel Programming on Clusters of Multi-Core SMP Nodes", *PDP* 2009.
10. P. Jorion, *Value at Risk*, 3rd ed., McGraw-Hill, 2006.
11. A. Karp, H. Flatt, "Measuring Parallel Processor Performance", *CACM* 33(5), 1990.
