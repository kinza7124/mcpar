<p align="center"><img src="docs/logo/mcpar-logo.svg" alt="mcpar logo" width="420"></p>

# mcpar: reproducible hybrid MPI + OpenMP Monte Carlo for option pricing and VaR, with an MCP interface

**Author:** Kinza (23K-0842) · Parallel & Distributed Computing, FAST NUCES Karachi (Sir Kashif)

`mcpar` is a C++20 Monte Carlo engine that prices options (European, Asian, down-and-out barrier) and
estimates portfolio Value at Risk / Expected Shortfall with up to billions of paths. It is parallelised with
**MPI across processes and OpenMP across threads**. A counter-based RNG (Philox4x32-10) keyed by global
path id makes results **bitwise identical for any ranks × threads split**. The engine is wrapped as an
**MCP server**, so an LLM client (Claude Desktop, Claude Code, …) can price options and run benchmarks
in natural language.

| Piece | Where |
|---|---|
| Engine library (Philox, normals, Welford, models, payoffs, MPI driver, VaR) | `core/` |
| CLI `mcpricer`, serial baseline `mcserial`, RNG dumper `mcrng` | `cli/` |
| Unit tests (Catch2), MPI integration tests | `tests/` |
| Benchmark harness, analysis | `bench/` (raw + summary CSVs in `bench/results/`) |
| MCP server (9 tools, 1 resource, 2 prompts) | `mcp-server/` |
| Results dashboard | `dashboard/index.html` |
| Report | `report/report.md` |
| Design decisions | `docs/DECISIONS.md`, demo transcript `docs/demo.md` |
| Viva guide (code walkthrough + likely questions) | `docs/VIVA.md` |

## Quick start (Ubuntu 24.04, native or WSL2)

The repo lives on the E: drive (`E:\pdc-`, which is `/mnt/e/pdc-` inside WSL). Everything the setup
downloads or builds stays in this folder: `.venv/` (Python), `.cache/` (pip/apt downloads), `build/`.

```bash
# From Windows: open Ubuntu with   wsl -d Ubuntu   then:
cd /mnt/e/pdc-
./setup.sh                     # once: missing apt packages (asks for sudo), .venv/, build, all tests
make demo                      # price an option; same result hash for 1x4, 2x2, 4x1 ranks x threads
make mcp-demo                  # drive the engine through the MCP server (writes docs/demo.md)

# day-to-day
make build                     # -O2 Release build into build/
make test                      # Catch2 unit tests + mpirun integration tests (~20 s)
make test-mcp                  # MCP server tests
mpirun -np 2 ./build/cli/mcpricer --config examples/european.json --threads 2
```

### On an Ubuntu 24.04 virtual machine (VirtualBox)

Inside a fresh Ubuntu 24.04 Desktop VM (4 CPUs, 6 GB RAM recommended), open a Terminal and run:

```bash
sudo apt update && sudo apt install -y git gh
gh auth login                                   # the repo is private: log in to GitHub
gh repo clone kinza7124/mcpar && cd mcpar
./setup.sh                                      # installs compilers/MPI/libraries, builds, runs all tests
make demo
```

In the VM, `mpirun` sees the VM's virtual CPUs. With 4 vCPUs, `-np 4` works; for more ranks than vCPUs add
`--oversubscribe`. Timings inside a VM are slower than on bare metal (especially when VirtualBox runs on top of
Hyper-V/WSL2), so use the VM to demonstrate correctness and reproducibility; the benchmark numbers in the report
were measured on the host.

Output (abridged) for `examples/european.json` (10⁷ paths, antithetic + control variate):

```json
{ "estimate": 10.44718, "std_error": 0.00087, "ci95": [10.44547, 10.44889],
  "reference": { "method": "black_scholes", "value": 10.450584, "z_score": -3.9 },
  "variance_reduction": { "applied": ["antithetic","control_variate"], "vrf": 28.6 },
  "parallel": { "ranks": 2, "threads_per_rank": 2, "reduction": "deterministic" },
  "reproducibility": { "seed": 42, "rng": "philox", "result_hash": "sha256:74e9ad45…" } }
```

(Seed 42 at 10⁷ paths happens to be a 3.9σ draw. Over 300 other seeds the estimator is unbiased with
correct coverage; see `docs/DECISIONS.md` D17.) Change `-np` / `--threads` and the `result_hash` stays the same.

Other examples: `examples/asian.json`, `examples/barrier.json`, `examples/var_single.json`,
`examples/var_portfolio.json`. The config schema is in `spec.md` §7.

## MCP server

```bash
MCPAR_BIN=$PWD/build/cli/mcpricer .venv/bin/python mcp-server/server.py   # stdio (venv made by ./setup.sh)
make test-mcp                                                              # unit + integration tests
```

Tools: `black_scholes`, `price_option`, `compute_var`, `run_benchmark`, `get_job_status`, `get_job_result`,
`cancel_job`, `list_jobs`, `get_convergence`. Resource: `mcpar://benchmarks/latest`. Prompts:
`explain_result`, `scaling_report`. Runs up to `MCPAR_SYNC_PATHS` (5·10⁷) paths return directly; larger
runs return a `job_id`. Safety limits are env-configurable: `MCPAR_MAX_RANKS=8`, `MCPAR_MAX_THREADS=8`,
`MCPAR_MAX_PATHS=5e9`, `MCPAR_MAX_RUNTIME_S=600`, `MCPAR_MAX_CONCURRENT_JOBS=2`. Requests over a limit are
rejected with a message naming the limit.

**Claude Desktop on Windows** (server runs inside WSL). Add to `%APPDATA%\Claude\claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "mcpar": {
      "command": "wsl.exe",
      "args": ["-d", "Ubuntu", "-e", "env", "MCPAR_BIN=/mnt/e/pdc-/build/cli/mcpricer",
               "/mnt/e/pdc-/.venv/bin/python", "/mnt/e/pdc-/mcp-server/server.py"]
    }
  }
}
```

**Claude Code** (from inside WSL, in the repo):

```bash
claude mcp add mcpar --env MCPAR_BIN=$PWD/build/cli/mcpricer -- $PWD/.venv/bin/python $PWD/mcp-server/server.py
```

Sample prompts:
- "What's the Black-Scholes price and Greeks of a 6-month 105-strike put, spot 100, vol 25%, r 3%?"
- "Price it by Monte Carlo with 20 million paths and antithetic variates. Does it agree with Black-Scholes?"
- "Re-run with 4 ranks × 1 thread and then 1 × 4. Is the result hash identical?"
- "Price a 12-date arithmetic Asian call with the geometric control variate. How big is the VRF?"
- "Compute the 10-day 99% VaR and ES of my portfolio: …"
- "Run a strong-scaling benchmark up to 4 cores and summarise speedup and efficiency."

A recorded session over stdio is in [`docs/demo.md`](docs/demo.md).

## Benchmarks, dashboard and report

```bash
make native                    # -O3 -march=native benchmark build into build-native/
make bench-smoke               # < 2 min sanity run
bench/run_all.sh               # full campaign (~70 min): serial, strong, weak, RQ1 grid, chunk, RQ2, RQ3, RQ4
python3 bench/analyze.py       # summaries -> bench/results/summary/
python3 -m http.server 8000    # then open http://localhost:8000/dashboard/
```

The dashboard reads the CSVs in `bench/results/` (use `?results=<path>` for another directory) and shows
the environment panel, strong/weak scaling, the RQ1 split heatmap, RQ2 error-vs-time, the RQ3 hash matrix and
stream tests, RQ4 VaR error, and the chunk-size sweep. The write-up with every number traced to
`bench/results/` is in [`report/report.md`](report/report.md).

## Demo script (2–3 min)

1. `mpirun -np 2 ./build/cli/mcpricer --config examples/european.json --threads 2`: MC price vs Black-Scholes.
2. Ask Claude: *"Price a 1-year ATM call with 10 million paths using antithetic and control variates."*
3. `mpirun -np 4 … --threads 1` and `mpirun -np 1 … --threads 4`: same `result_hash`.
4. Open the dashboard.

## Paper

An IEEE-format paper (`IEEEtran`, conference) is in `report/ieee/`: `mcpar.tex`, `refs.bib`, figures generated
from the benchmark CSVs by `make_figures.py`, and the compiled `mcpar.pdf`. Rebuild with:

```bash
make paper                     # figures from bench/results/ + pdflatex/bibtex (needs ./setup.sh --latex)
```
