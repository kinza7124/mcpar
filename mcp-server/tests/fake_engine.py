#!/usr/bin/env python3
"""Stand-in for mcpricer used by the MCP unit tests. Behaviour is keyed on sim.paths:
  13 -> sleep 60 s (timeout / cancel tests);  666 -> exit 3 with a JSON error;  otherwise -> fake result."""
import json
import sys
import time

args = sys.argv[1:]
cfg = json.load(open(args[args.index("--config") + 1]))
out = args[args.index("--out") + 1]
paths = cfg["sim"]["paths"]
if paths == 13:
    time.sleep(60)
if paths == 666:
    err = {"status": "error", "error": {"type": "runtime_error", "message": "simulated engine failure"}}
    json.dump(err, open(out, "w"))
    print(json.dumps(err))
    sys.exit(3)
threads = int(args[args.index("--threads") + 1])
res = {"status": "ok", "task": cfg["task"], "estimate": 10.45, "std_error": 0.01, "ci95": [10.43, 10.47],
       "reference": {"method": "black_scholes", "value": 10.4506, "abs_error": 0.0006, "z_score": -0.06},
       "variance_reduction": {"applied": cfg["sim"].get("variance_reduction", []), "vrf": 1.0},
       "paths_used": paths, "convergence": [{"paths": 1000, "estimate": 10.3, "std_error": 0.3},
                                           {"paths": paths, "estimate": 10.45, "std_error": 0.01}],
       "parallel": {"ranks": 1, "threads_per_rank": threads}, "timing": {"total_s": 0.01},
       "reproducibility": {"seed": cfg["sim"]["seed"], "result_hash": "sha256:fake"}}
json.dump(res, open(out, "w"))
print(json.dumps(res))
