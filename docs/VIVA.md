# Viva guide: mcpar

A short map of the code and answers to the questions most likely to come up. Every number here comes
from `bench/results/` (see `report/report.md` and `report/ieee/mcpar.pdf` for the full write-up).

## 1. The project in three sentences

`mcpar` is a Monte Carlo engine in C++20 that prices options (European, Asian, barrier) and computes a
portfolio's Value at Risk (VaR) and Expected Shortfall (ES). It runs in parallel with **MPI between
processes** and **OpenMP between threads inside each process**, and gives the **bitwise same answer for any
ranks × threads split**. It is wrapped as an **MCP server**, so an AI assistant can call it as a tool.

## 2. Live demo (run these in the viva)

```bash
cd ~/mcpar      # Ubuntu VM (in WSL: cd /mnt/e/pdc-)
make demo        # 1) price a call on 2 ranks x 2 threads, compare with Black-Scholes
                 # 2) same run on 1x4, 2x2, 4x1: the result_hash is identical every time
make test        # unit tests + MPI integration tests (~20 s)
make mcp-demo    # an MCP client calls the server's tools (black_scholes, price_option, compute_var, ...)
mpirun -np 2 ./build/cli/mcpricer --config examples/var_portfolio.json --threads 2   # VaR / ES
```

## 3. Code map (read in this order)

| # | File | What to say about it |
|---|------|----------------------|
| 1 | `cli/main.cpp` | Program entry. `MPI_Init_thread(FUNNELED)`, rank 0 reads the JSON config and broadcasts it with `MPI_Bcast`, then calls `run_task`. Exit codes 0 / 2 (bad config) / 3 (runtime error). |
| 2 | `core/include/mcpar/engine.hpp` | `ChunkPlan`: how work is split. Paths are cut into chunks of C paths; chunk k goes to rank `k % P`. Every rank computes this itself, so sharing out the work needs no communication. |
| 3 | `core/src/engine.cpp` §3 `run_price` | The heart. Setup, then `#pragma omp parallel` + `omp for schedule(dynamic,1)` over the rank's chunks, then the MPI combine, then rank 0 writes the JSON. |
| 4 | `core/include/mcpar/rng_philox.hpp` | The random numbers. Philox is a *counter-based* generator: random numbers = scramble(counter = path id, key = seed). Path i gets the same numbers on any rank or thread. |
| 5 | `core/include/mcpar/normal.hpp` | Uniforms → normals: Box-Muller (default) or inverse CDF (AS241). |
| 6 | `core/include/mcpar/payoffs.hpp`, `models.hpp` | GBM step `S·exp(drift + vol·Z)`; European, Asian and barrier payoffs; Cholesky for correlated assets. |
| 7 | `core/include/mcpar/stats.hpp` | Welford running mean/variance and the Chan merge, which combines two partial results exactly. `PriceAcc` = 9 doubles, so MPI can send it as a plain array. |
| 8 | `core/src/engine.cpp` §2 | The two combine modes: `reduce_fast` (custom `MPI_Op` + `MPI_Reduce`) and `gather_by_chunk` (`MPI_Gatherv`, then fold in chunk order → deterministic). |
| 9 | `core/src/engine.cpp` §4 `run_var` | Distributed VaR without sorting: pilot run → histogram → find the bin with the quantile → re-simulate the same paths into a finer histogram of that one bin. |
| 10 | `core/include/mcpar/blackscholes.hpp` | Closed-form prices used to check the Monte Carlo answers. |
| 11 | `mcp-server/server.py`, `jobs.py` | MCP tools. Small runs return directly; big runs become background jobs (`get_job_status`, `cancel_job`) with limits on ranks, threads, paths and run time. |
| 12 | `bench/harness.py`, `analyze.py`, `logic_checks.py` | Benchmarks → CSV → summaries and statistical checks. |

Other programs: `cli/serial.cpp` (`mcserial`, the plain serial loop used as the speedup baseline) and
`cli/rng_dump.cpp` (`mcrng`, dumps random numbers for the stream-independence tests).

## 4. How one run works (draw this on the board)

```
N paths ──cut into chunks of C──▶ chunk 0 | chunk 1 | chunk 2 | chunk 3 | ...
                                   rank 0    rank 1    rank 0    rank 1        (chunk k → rank k % P)
inside each rank: OpenMP threads take chunks one by one (schedule(dynamic,1))
each chunk → its own result slot (64-byte aligned → no false sharing, no locks)
MPI: rank 0 collects the slots (Gatherv, deterministic) or one partial per rank (Reduce, fast)
rank 0: estimate, standard error, 95% CI, compare with Black-Scholes, print JSON
```

## 5. Key ideas in plain words

- **Why hybrid MPI + OpenMP?** MPI scales across machines (separate memory, explicit messages). OpenMP
  uses the cores of one machine with shared memory and no copying. Hybrid = one MPI rank per node/socket,
  threads inside.
- **`MPI_THREAD_FUNNELED`**: threads exist, but only the main thread makes MPI calls. All MPI calls are
  outside the OpenMP regions, which is the simplest safe level.
- **Static cyclic split over ranks, dynamic over threads**: ranks need no messages to agree on work;
  threads balance load dynamically (path-dependent options have uneven cost).
- **False sharing**: two threads writing to the same 64-byte cache line slow each other down. Each chunk's
  slot is `alignas(64)` (`Padded<Acc>` in `engine.cpp`).
- **Reproducibility**: (1) Philox numbers depend only on (seed, path id); (2) deterministic mode folds the
  chunk results in chunk-id order, always the same floating-point sequence. Both together make the answer
  independent of P and T. Floating-point `+` is not associative, which is why the order matters.
- **Welford + Chan merge**: one-pass, numerically stable mean/variance; two partial accumulators can be merged
  exactly, so each chunk is independent.
- **Antithetic variates**: use Z and −Z as a pair; their errors partly cancel.
- **Control variate**: subtract β·(X − E[X]) where X is correlated with the payoff and E[X] is known
  (S_T for European, the geometric Asian price for the arithmetic Asian). Variance shrinks by (1 − ρ²).
- **VaR without a global sort**: sorting 10⁹ losses would need them all on one node. Instead every rank
  counts losses into a histogram (B integers); summing histograms is exact and cheap. A second pass re-simulates
  the *same* paths (possible because Philox is counter-based) and refines only the bin that holds the quantile.
- **MCP (Model Context Protocol)**: a standard way for AI assistants to call tools. The server describes its
  tools with typed parameters; the assistant calls them and gets JSON back.

## 6. Results to remember

| Question | Result |
|---|---|
| Strong scaling (N = 10⁹) | 1 core: 65.5 s. 4 cores: **3.09×**. 8 SMT threads: **5.16×** |
| Why not 4× on 4 cores? | Control experiment: independent serial copies, no MPI/OpenMP at all, already slow down 1.14× (2 copies) and 1.42× (4 copies), from the laptop's power/clock limit. The engine's own overhead is too small to measure. |
| RQ1: best ranks × threads split? | No split is significantly better (Welch t-tests, Bonferroni, smallest p = 0.30). Honest negative result. |
| RQ2: variance reduction | Antithetic + control variate: **≈ 50×** less work for the same error (European), **≈ 1 900×** (arithmetic Asian). CI coverage 90–100%. |
| RQ3: reproducibility | Deterministic mode: **1 hash across 9 configurations**. Fast mode differs by ≤ 2·10⁻¹⁴. Naive mt19937 per thread: 9 different answers. Stream tests 9/9 pass. |
| RQ4: distributed VaR | Refined VaR within 0.98 fine bins of the exact sorted answer; communication ≈ 33 KB per rank per pass, **independent of N**. |
| Engine vs plain loop at 1 core | Engine 1.22–1.30× slower (it keeps extra statistics per path). Best parallel run is still 4.2× faster than the plain serial loop. |

## 7. Likely questions, short answers

1. **What happens if one rank fails?** Errors found on rank 0 are broadcast (`bcast_error`) so every rank
   throws together and nobody hangs in a later MPI call. The CLI returns exit code 3.
2. **Why `schedule(dynamic,1)`?** Chunks are large (default 65 536 paths), so the scheduling overhead is tiny
   and load balance is automatic.
3. **Why does fast mode differ in the last digits?** `MPI_Reduce` combines ranks in a tree whose shape
   depends on P; floating-point addition is not associative.
4. **Cost of deterministic mode?** It sends one 72-byte accumulator per chunk instead of one per rank: a few
   KB to MB, negligible against minutes of compute.
5. **Why Philox instead of `rand()` or mt19937?** mt19937 has state, so the numbers a path gets depend on
   which thread ran it and in what order. Philox jumps straight to any path id in O(1).
6. **How do you know the price is right?** Black-Scholes closed form (European), the geometric Asian closed
   form, a barrier approximation (BGK shift), and z-scores / CI coverage over many seeds in the tests.
7. **Amdahl / Karp-Flatt?** The experimentally determined serial fraction *falls* with p (0.21 → 0.08), so the
   loss is not a serial section or communication; the control experiment points to the hardware.
8. **Why `-O2` for tests but `-O3 -march=native` for benchmarks?** Native vector instructions can change
   floating-point results slightly; the reproducibility checks use the portable build. Never `-ffast-math`.
9. **How does the MCP server stop a huge request?** Limits (`MCPAR_MAX_PATHS`, ranks, threads, run time,
   concurrent jobs) are checked before launching; jobs run as a process group that is killed on timeout or
   cancel.
10. **Weak scaling?** N grows with p (2.5·10⁸ per core); time should stay flat. See `bench/results/weak/`.
