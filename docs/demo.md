# MCP demo transcript

Recorded 2026-11-29 19:18 by `mcp-server/demo_client.py`: an MCP client connected to `server.py` over **stdio** (the same transport Claude Desktop / Claude Code use). Each step shows the user's natural-language request, the tool call an LLM client makes for it, and the server's real response from the engine (WSL2, i5-1135G7).

## Tools exposed

| tool | description |
|---|---|
| `black_scholes` | Closed-form Black-Scholes price and Greeks for a European option (instant, no MPI). |
| `price_option` | Price an option by Monte Carlo on the hybrid MPI+OpenMP engine (GBM model). |
| `compute_var` | Portfolio Value at Risk and Expected Shortfall by Monte Carlo (correlated GBM, distributed histogram). |
| `run_benchmark` | Launch a benchmark campaign (always asynchronous; returns a job_id). |
| `get_job_status` | Status of a job: queued | running | done | failed | cancelled, with elapsed time and a progress estimate. |
| `get_job_result` | Full result JSON of a finished job (price/VaR result or benchmark tables). |
| `cancel_job` | Cancel a queued or running job (kills the whole mpirun process group). |
| `list_jobs` | Most recent jobs first (id, kind, state, elapsed). |
| `get_convergence` | Error-vs-samples data (estimate and std error after k chunks) of a finished deterministic price job. |

Resource: `mcpar://benchmarks/latest`. Prompts: `explain_result`, `scaling_report`.

## 1. "What's the Black-Scholes price and delta of a 1-year ATM call, S=100, r=5%, vol=20%?"

**Tool call** `black_scholes`
```json
{
  "s0": 100,
  "strike": 100,
  "r": 0.05,
  "sigma": 0.2,
  "T": 1,
  "style": "call"
}
```

**Response** (ok, 0.85 s round trip)
> Black-Scholes call: price 10.4506; delta 0.6368, gamma 0.01876, vega 0.3752 per vol point, theta -0.0176/day.

```json
{
  "price": 10.450583572185565,
  "greeks": {
    "delta": 0.6368306511756191,
    "gamma": 0.018762017345846895,
    "vega": 37.52403469169379,
    "vega_per_vol_point": 0.3752403469169379,
    "theta_per_year": -6.414027546438197,
    "theta_per_day": -0.01757267820941972,
    "rho": 53.232481545376345
  },
  "d1": 0.35000000000000003,
  "d2": 0.15000000000000002,
  "params": {
    "s0": 100.0,
    "strike": 100.0,
    "r": 0.05,
    "sigma": 0.2,
    "T": 1.0,
    "style": "call"
  },
  "method": "black_scholes_closed_form",
  "summary": "Black-Scholes call: price 10.4506; delta 0.6368, gamma 0.01876, vega 0.3752 per vol point, theta -0.0176/day."
}
```

## 2. "Now price the same call by Monte Carlo with 10 million paths on 2 MPI ranks x 2 threads, using antithetic and control variates."

**Tool call** `price_option`
```json
{
  "paths": 10000000,
  "ranks": 2,
  "threads": 2,
  "seed": 42,
  "variance_reduction": [
    "antithetic",
    "control_variate"
  ]
}
```

**Response** (ok, 0.74 s round trip)
> Estimate 10.447179 ± 0.00087 (1 s.e.), 95% CI [10.44547, 10.44889] from 1e+07 paths, seed 42. black_scholes: 10.450584 (z = -3.91). Variance reduction antithetic+control_variate: VRF 28.6. 2 ranks x 2 threads, 0.150 s.

```json
{
  "ci95": [
    10.445472088830625,
    10.448886182366268
  ],
  "estimate": 10.447179135598446,
  "parallel": {
    "chunk_size": 65536,
    "chunks": 77,
    "comm_bytes": 5544.0,
    "ranks": 2,
    "reduction": "deterministic",
    "threads_per_rank": 2
  },
  "paths_used": 10000000.0,
  "reference": {
    "abs_error": 0.003404436587118198,
    "method": "black_scholes",
    "value": 10.450583572185565,
    "z_score": -3.908840240457926
  },
  "reproducibility": {
    "deterministic": true,
    "normal": "box_muller",
    "result_hash": "sha256:74e9ad45e0bf1f70d27455e7a5cca11b12766d7bddd039cc763a27e1dbfa1130",
    "rng": "philox",
    "seed": 42
  },
  "status": "ok",
  "std_error": 0.0008709582325419786,
  "task": "price",
  "timing": {
    "reduce_s": 0.0005306610000000156,
    "setup_s": 2.8427e-05,
    "simulate_s": 0.150297048,
    "total_s": 0.150392168
  },
  "units": 5000000.0,
  "variance_reduction": {
    "applied": [
      "antithetic",
      "control_variate"
    ],
    "beta": 2.5049955322873236,
    "control_mean": 100.0,
    "rho2": 0.9299548260060749,
    "var_plain_per_eval": 216.74256586610258,
    "vrf": 28.572586305055687
  },
  "job_id": "20261129-191834-44f20e",
  "summary": "Estimate 10.447179 \u00b1 0.00087 (1 s.e.), 95% CI [10.44547, 10.44889] from 1e+07 paths, seed 42. black_scholes: 10.450584 (z = -3.91). Variance reduction antithetic+control_variate: VRF 28.6. 2 ranks x 2 threads, 0.150 s."
}
```

## 3. "Run it again with 4 ranks x 1 thread. Is the answer the same?"

**Tool call** `price_option`
```json
{
  "paths": 10000000,
  "ranks": 4,
  "threads": 1,
  "seed": 42,
  "variance_reduction": [
    "antithetic",
    "control_variate"
  ]
}
```

**Response** (ok, 0.90 s round trip)
> Estimate 10.447179 ± 0.00087 (1 s.e.), 95% CI [10.44547, 10.44889] from 1e+07 paths, seed 42. black_scholes: 10.450584 (z = -3.91). Variance reduction antithetic+control_variate: VRF 28.6. 4 ranks x 1 threads, 0.230 s.

```json
{
  "ci95": [
    10.445472088830625,
    10.448886182366268
  ],
  "estimate": 10.447179135598446,
  "parallel": {
    "chunk_size": 65536,
    "chunks": 77,
    "comm_bytes": 5544.0,
    "ranks": 4,
    "reduction": "deterministic",
    "threads_per_rank": 1
  },
  "paths_used": 10000000.0,
  "reference": {
    "abs_error": 0.003404436587118198,
    "method": "black_scholes",
    "value": 10.450583572185565,
    "z_score": -3.908840240457926
  },
  "reproducibility": {
    "deterministic": true,
    "normal": "box_muller",
    "result_hash": "sha256:74e9ad45e0bf1f70d27455e7a5cca11b12766d7bddd039cc763a27e1dbfa1130",
    "rng": "philox",
    "seed": 42
  },
  "status": "ok",
  "std_error": 0.0008709582325419786,
  "task": "price",
  "timing": {
    "reduce_s": 0.05686962300000001,
    "setup_s": 0.000106351,
    "simulate_s": 0.229728863,
    "total_s": 0.229840936
  },
  "units": 5000000.0,
  "variance_reduction": {
    "applied": [
      "antithetic",
      "control_variate"
    ],
    "beta": 2.5049955322873236,
    "control_mean": 100.0,
    "rho2": 0.9299548260060749,
    "var_plain_per_eval": 216.74256586610258,
    "vrf": 28.572586305055687
  },
  "job_id": "20261129-191835-25fadc",
  "summary": "Estimate 10.447179 \u00b1 0.00087 (1 s.e.), 95% CI [10.44547, 10.44889] from 1e+07 paths, seed 42. black_scholes: 10.450584 (z = -3.91). Variance reduction antithetic+control_variate: VRF 28.6. 4 ranks x 1 threads, 0.230 s."
}
```

## 4. "And with 1 rank x 4 threads?"

**Tool call** `price_option`
```json
{
  "paths": 10000000,
  "ranks": 1,
  "threads": 4,
  "seed": 42,
  "variance_reduction": [
    "antithetic",
    "control_variate"
  ]
}
```

**Response** (ok, 0.80 s round trip)
> Estimate 10.447179 ± 0.00087 (1 s.e.), 95% CI [10.44547, 10.44889] from 1e+07 paths, seed 42. black_scholes: 10.450584 (z = -3.91). Variance reduction antithetic+control_variate: VRF 28.6. 1 ranks x 4 threads, 0.227 s.

```json
{
  "ci95": [
    10.445472088830625,
    10.448886182366268
  ],
  "estimate": 10.447179135598446,
  "parallel": {
    "chunk_size": 65536,
    "chunks": 77,
    "comm_bytes": 5544.0,
    "ranks": 1,
    "reduction": "deterministic",
    "threads_per_rank": 4
  },
  "paths_used": 10000000.0,
  "reference": {
    "abs_error": 0.003404436587118198,
    "method": "black_scholes",
    "value": 10.450583572185565,
    "z_score": -3.908840240457926
  },
  "reproducibility": {
    "deterministic": true,
    "normal": "box_muller",
    "result_hash": "sha256:74e9ad45e0bf1f70d27455e7a5cca11b12766d7bddd039cc763a27e1dbfa1130",
    "rng": "philox",
    "seed": 42
  },
  "status": "ok",
  "std_error": 0.0008709582325419786,
  "task": "price",
  "timing": {
    "reduce_s": 5.929900000001265e-05,
    "setup_s": 5.1936e-05,
    "simulate_s": 0.226667021,
    "total_s": 0.226778256
  },
  "units": 5000000.0,
  "variance_reduction": {
    "applied": [
      "antithetic",
      "control_variate"
    ],
    "beta": 2.5049955322873236,
    "control_mean": 100.0,
    "rho2": 0.9299548260060749,
    "var_plain_per_eval": 216.74256586610258,
    "vrf": 28.572586305055687
  },
  "job_id": "20261129-191836-57236b",
  "summary": "Estimate 10.447179 \u00b1 0.00087 (1 s.e.), 95% CI [10.44547, 10.44889] from 1e+07 paths, seed 42. black_scholes: 10.450584 (z = -3.91). Variance reduction antithetic+control_variate: VRF 28.6. 1 ranks x 4 threads, 0.227 s."
}
```

## 5. "Price a 12-date arithmetic Asian call (K=100) with the geometric control variate, 4 million paths."

**Tool call** `price_option`
```json
{
  "option_type": "asian",
  "steps": 12,
  "paths": 4000000,
  "ranks": 2,
  "threads": 2,
  "variance_reduction": [
    "control_variate"
  ]
}
```

**Response** (ok, 1.37 s round trip)
> Estimate 6.155989 ± 0.00012 (1 s.e.), 95% CI [6.15576, 6.15622] from 4e+06 paths, seed 42. Variance reduction control_variate: VRF 1287.2. 2 ranks x 2 threads, 0.724 s.

```json
{
  "ci95": [
    6.155756156224116,
    6.156221176242171
  ],
  "estimate": 6.155988666233143,
  "parallel": {
    "chunk_size": 65536,
    "chunks": 62,
    "comm_bytes": 4464.0,
    "ranks": 2,
    "reduction": "deterministic",
    "threads_per_rank": 2
  },
  "paths_used": 4000000.0,
  "reference": null,
  "reproducibility": {
    "deterministic": true,
    "normal": "box_muller",
    "result_hash": "sha256:06a9c5a107c9197032c914ac42120e988743afa3753890680e47288048ac4bf8",
    "rng": "philox",
    "seed": 42
  },
  "status": "ok",
  "std_error": 0.00011862973547534654,
  "task": "price",
  "timing": {
    "reduce_s": 0.009197837999999958,
    "setup_s": 2.4298e-05,
    "simulate_s": 0.723690574,
    "total_s": 0.723770184
  },
  "units": 4000000.0,
  "variance_reduction": {
    "applied": [
      "control_variate"
    ],
    "beta": 1.031466115779874,
    "control_mean": 5.94020022163352,
    "rho2": 0.9992231205061702,
    "var_plain_per_eval": 72.4591870462448,
    "vrf": 1287.200921046745
  },
  "job_id": "20261129-191837-84a9cb",
  "summary": "Estimate 6.155989 \u00b1 0.00012 (1 s.e.), 95% CI [6.15576, 6.15622] from 4e+06 paths, seed 42. Variance reduction control_variate: VRF 1287.2. 2 ranks x 2 threads, 0.724 s."
}
```

## 6. "What's the 10-day 99% VaR and Expected Shortfall of 200 EQ1 @150 (vol 30%), 500 EQ2 @80 (vol 22%) and 400 BOND @100 (vol 5%), correlations 0.6 / -0.2 / -0.1?"

**Tool call** `compute_var`
```json
{
  "assets": [
    {
      "name": "EQ1",
      "s0": 150,
      "mu": 0.08,
      "sigma": 0.3
    },
    {
      "name": "EQ2",
      "s0": 80,
      "mu": 0.06,
      "sigma": 0.22
    },
    {
      "name": "BOND",
      "s0": 100,
      "mu": 0.03,
      "sigma": 0.05
    }
  ],
  "weights": [
    200,
    500,
    400
  ],
  "correlation": [
    [
      1,
      0.6,
      -0.2
    ],
    [
      0.6,
      1,
      -0.1
    ],
    [
      -0.2,
      -0.1,
      1
    ]
  ],
  "horizon": 0.03968253968253968,
  "confidence": 0.99,
  "paths": 10000000,
  "ranks": 2,
  "threads": 2
}
```

**Response** (ok, 1.74 s round trip)
> 99% VaR 6748.06, ES 7694.79 on a portfolio worth 110000.00 over 0.03968 y; VaR 95% CI [6741.70, 6754.43], quantisation bound 0.00299.

```json
{
  "ci95": [
    6741.697281949536,
    6754.430821380861
  ],
  "confidence": 0.99,
  "es": 7694.7903683492805,
  "exact": null,
  "histogram": {
    "bins": 4096,
    "coarse_bin_width": 12.254742000552955,
    "fine_bin_width": 0.0029918803712287723,
    "overflow": 0,
    "quantization_bound": 0.0029918803712287723,
    "range": [
      -25318.900791523418,
      24876.522442741487
    ],
    "refined": true,
    "underflow": 0
  },
  "horizon": 0.03968253968253968,
  "loss_stats": {
    "max": 14518.494462927833,
    "mean": -239.3335819633947,
    "min": -19164.123649499757,
    "pilot_paths": 100000,
    "std": 3140.4874133404055
  },
  "parallel": {
    "chunk_size": 65536,
    "chunks": 153,
    "comm_bytes": 148384.0,
    "histogram_bytes_per_rank": 32784.0,
    "ranks": 2,
    "reduction": "deterministic",
    "threads_per_rank": 2
  },
  "paths_used": 10000000.0,
  "portfolio_value": 110000.0,
  "reference": null,
  "reproducibility": {
    "deterministic": true,
    "normal": "box_muller",
    "result_hash": "sha256:19c1c20e3470f67a5ed94782f48a1943ad39474b02801b92464c32d05684077d",
    "rng": "philox",
    "seed": 42
  },
  "status": "ok",
  "task": "var",
  "timing": {
    "exact_s": 3.989999999287619e-07,
    "pilot_s": 0.016529859,
    "reduce_s": 0.004935467999999998,
    "refine_s": 0.51351468,
    "simulate_s": 0.60118306,
    "total_s": 1.131345975
  },
  "var": 6748.064051665198,
  "job_id": "20261129-191838-c74eea",
  "summary": "99% VaR 6748.06, ES 7694.79 on a portfolio worth 110000.00 over 0.03968 y; VaR 95% CI [6741.70, 6754.43], quantisation bound 0.00299."
}
```

## 7. "Price that European call with a billion paths."

**Tool call** `price_option`
```json
{
  "paths": 1000000000,
  "ranks": 2,
  "threads": 4,
  "variance_reduction": [
    "antithetic",
    "control_variate"
  ]
}
```

**Response** (ok, 0.13 s round trip)
> Large run (1e+09 paths > MCPAR_SYNC_PATHS=5e+07) submitted as job 20261129-191840-65f31d. Poll get_job_status, then get_job_result.

```json
{
  "job_id": "20261129-191840-65f31d",
  "state": "queued",
  "mode": "async",
  "summary": "Large run (1e+09 paths > MCPAR_SYNC_PATHS=5e+07) submitted as job 20261129-191840-65f31d. Poll get_job_status, then get_job_result.",
  "params": {
    "model": {
      "type": "gbm",
      "s0": 100.0,
      "r": 0.05,
      "sigma": 0.2,
      "T": 1.0
    },
    "option": {
      "type": "european",
      "style": "call",
      "strike": 100.0,
      "steps": 1
    },
    "paths": 1000000000,
    "ranks": 2,
    "threads": 4,
    "seed": 42,
    "variance_reduction": [
      "antithetic",
      "control_variate"
    ],
    "deterministic": true
  }
}
```

## 8. "Try 10 billion paths on 16 ranks."

**Tool call** `price_option`
```json
{
  "paths": 10000000000,
  "ranks": 16
}
```

**Response** (error, 0.00 s round trip)
> Error executing tool price_option: paths=1e+10 exceeds the limit MCPAR_MAX_PATHS=5e+09; request fewer paths or raise the limit in the server environment

## 9. "How is the billion-path job doing?"

**Tool call** `get_job_status`
```json
{
  "job_id": "20261129-191840-65f31d"
}
```

> Job 20261129-191840-65f31d is running, elapsed 3.1 s.

```json
{
  "job_id": "20261129-191840-65f31d",
  "kind": "price",
  "state": "running",
  "progress_estimate": 0.34,
  "elapsed_s": 3.063,
  "created": "2026-11-29T19:18:40",
  "timeout_s": 600,
  "returncode": null,
  "error": null,
  "params": {
    "model": {
      "type": "gbm",
      "s0": 100.0,
      "r": 0.05,
      "sigma": 0.2,
      "T": 1.0
    },
    "option": {
      "type": "european",
      "style": "call",
      "strike": 100.0,
      "steps": 1
    },
    "paths": 1000000000,
    "ranks": 2,
    "threads": 4,
    "seed": 42,
    "variance_reduction": [
      "antithetic",
      "control_variate"
    ],
    "deterministic": true
  },
  "summary": "Job 20261129-191840-65f31d is running, elapsed 3.1 s."
}
```

## 10. "Show me the result."

**Tool call** `get_job_result`

> Estimate 10.450515 ± 8.7e-05 (1 s.e.), 95% CI [10.45034, 10.45068] from 1e+09 paths, seed 42. black_scholes: 10.450584 (z = -0.79). Variance reduction antithetic+control_variate: VRF 28.7. 2 ranks x 4 threads, 8.358 s.

```json
{
  "estimate": 10.450514550424487,
  "std_error": 8.695154135916186e-05,
  "ci95": [
    10.450344128535022,
    10.450684972313951
  ],
  "reference": {
    "abs_error": 6.902176107814739e-05,
    "method": "black_scholes",
    "value": 10.450583572185565,
    "z_score": -0.7937957165479821
  },
  "variance_reduction": {
    "applied": [
      "antithetic",
      "control_variate"
    ],
    "beta": 2.506687849924319,
    "control_mean": 100.0,
    "rho2": 0.9300707769809771,
    "var_plain_per_eval": 216.66102233601325,
    "vrf": 28.65670269909966
  },
  "parallel": {
    "chunk_size": 65536,
    "chunks": 7630,
    "comm_bytes": 549360.0,
    "ranks": 2,
    "reduction": "deterministic",
    "threads_per_rank": 4
  },
  "timing": {
    "reduce_s": 0.019035714000001036,
    "setup_s": 0.000296962,
    "simulate_s": 8.356422767,
    "total_s": 8.357712001
  },
  "reproducibility": {
    "deterministic": true,
    "normal": "box_muller",
    "result_hash": "sha256:9a907b387afb78afd8e776cc7b7a44e4e75df156383eb36a900b9bbadd0248cc",
    "rng": "philox",
    "seed": 42
  }
}
```

## 11. "How did the error shrink with more paths?"

**Tool call** `get_convergence`

> 20 points from 1.31e+05 to 1e+09 paths; std error falls from 0.00763 to 8.7e-05 (~1/sqrt(N)). Final: Estimate 10.450515 ± 8.7e-05 (1 s.e.), 95% CI [10.45034, 10.45068] from 1e+09 paths, seed 42. black_scholes: 10.450584 (z = -0.79). Variance reduction antithetic+control_variate: VRF 28.7. 2 ranks x 4 threads, 8.358 s.

| paths | estimate | std error | abs error vs BS |
|---:|---:|---:|---:|
| 1.31e+05 | 10.453024 | 7.63e-03 | 2.44e-03 |
| 2.62e+05 | 10.454875 | 5.34e-03 | 4.29e-03 |
| 3.93e+05 | 10.451037 | 4.37e-03 | 4.54e-04 |
| 5.24e+05 | 10.450701 | 3.79e-03 | 1.17e-04 |
| 9.18e+05 | 10.450335 | 2.87e-03 | 2.49e-04 |
| 1.44e+06 | 10.449169 | 2.29e-03 | 1.41e-03 |
| 2.23e+06 | 10.447271 | 1.84e-03 | 3.31e-03 |
| 3.54e+06 | 10.448129 | 1.46e-03 | 2.45e-03 |
| 5.64e+06 | 10.447275 | 1.16e-03 | 3.31e-03 |
| 9.04e+06 | 10.447388 | 9.16e-04 | 3.20e-03 |
| 1.45e+07 | 10.448202 | 7.22e-04 | 2.38e-03 |
| 2.32e+07 | 10.449931 | 5.71e-04 | 6.52e-04 |
| 3.71e+07 | 10.450255 | 4.52e-04 | 3.28e-04 |
| 5.94e+07 | 10.450390 | 3.57e-04 | 1.94e-04 |
| 9.52e+07 | 10.450468 | 2.82e-04 | 1.15e-04 |
| 1.52e+08 | 10.450287 | 2.23e-04 | 2.97e-04 |
| 2.44e+08 | 10.450280 | 1.76e-04 | 3.04e-04 |
| 3.9e+08 | 10.450341 | 1.39e-04 | 2.42e-04 |
| 6.25e+08 | 10.450475 | 1.10e-04 | 1.09e-04 |
| 1e+09 | 10.450515 | 8.70e-05 | 6.90e-05 |

## Prompt template `explain_result`

> Call get_job_result with job_id='20261129-191840-65f31d'. Explain the result to a non-specialist in plain language: what the estimate means, what the standard error and 95% confidence interval say about its precision, how it compares with the closed-form reference (use the z-score: |z| < 2 is consistent), how much the variance-reduction techniques helped (VRF = equivalent multiple of plain paths), and how the run was parallelised (ranks x threads, wall time). Never quote the estimate without its uncertainty.

## Resource `mcpar://benchmarks/latest`

Tables available: chunk_summary, hybrid_summary, repro_summary, strong_summary, var_summary, vr_summary, weak_summary; headline:
```json
{
  "t11_s": 65.4599460988,
  "rq1_best_split": {
    "4": "2x2 (19.546s)",
    "8": "1x8 (14.225s)"
  },
  "serial": {
    "N": 200000000,
    "mean_s": 10.7225824,
    "std_s": 0.111194171058109,
    "scaled_to_strong_N_s": 53.612912,
    "engine_1x1_over_serial": 1.220973524042119,
    "best_speedup_vs_serial": 4.224939509285748
  },
  "best_chunk_size": 65536,
  "rq2": {
    "antithetic": {
      "mean_vrf": 2.0,
      "coverage": 0.9333333333333333,
      "efficiency_gain": 3.53
    },
    "antithetic+control_variate": {
      "mean_vrf": 28.66,
      "coverage": 0.9333333333333333,
      "efficiency_gain": 50.14
    },
    "control_variate": {
      "mean_vrf": 6.88,
      "coverage": 0.9666666666666667,
      "efficiency_gain": 6.88
    },
    "none": {
      "mean_vrf": 1.0,
      "coverage": 0.9,
      "efficiency_gain": 1.0
    }
  },
  "rq3": {
    "philox-det": {
      "configs": 9,
      "distinct_hashes": 1,
      "max_rel_dev": 0.0,
      "spread_in_std_errors": 0.0
    },
    "philox-fast": {
      "configs": 9,
      "distinct_hashes": 4,
      "max_rel_dev": 2.022694742758704e-14,
      "spread_in_std_errors": 7.689293606061578e-10
    },
    "mt19937-det": {
      "configs": 9,
      "distinct_hashes": 9,
      "max_rel_dev": 0.00011092618844692064,
      "spread_in_std_errors": 1.2709863780828714
    },
    "stream_tests": "9/9 passed"
  },
  "rq4": {
    "max_err_in_refined_bins": 0.9815924883382228
  }
}
```
