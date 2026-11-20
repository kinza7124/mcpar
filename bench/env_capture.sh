#!/usr/bin/env bash
# Record the hardware/software environment for every benchmark campaign -> bench/results/env.json
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${MCPAR_RESULTS:-$ROOT/bench/results}/env.json"
BIN="${MCPAR_BIN:-$ROOT/build-native/cli/mcpricer}"
mkdir -p "$(dirname "$OUT")"
flags="$(echo '{"task":"price","model":{"s0":100,"r":0.05,"sigma":0.2,"T":1},"option":{"type":"european","strike":100},"sim":{"paths":1000}}' \
  | "$BIN" --config - -q 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["environment"]["flags"])' || echo unknown)"
wsl=no; grep -qi microsoft /proc/version && wsl=yes
docker=no; [ -f /.dockerenv ] && docker=yes
python3 - "$OUT" "$flags" "$wsl" "$docker" <<'PY'
import json, subprocess, sys, platform, datetime
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e: return f"unavailable: {e}"
lscpu = sh("lscpu")
kv = {l.split(":",1)[0].strip(): l.split(":",1)[1].strip() for l in lscpu.splitlines() if ":" in l}
env = {
  "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
  "cpu_model": kv.get("Model name"), "sockets": kv.get("Socket(s)"), "cores_per_socket": kv.get("Core(s) per socket"),
  "threads_per_core": kv.get("Thread(s) per core"), "logical_cpus": kv.get("CPU(s)"), "numa_nodes": kv.get("NUMA node(s)"),
  "l3_cache": kv.get("L3 cache"), "memory": sh("free -h | awk '/Mem:/{print $2}'"),
  "kernel": platform.release(), "os": sh(". /etc/os-release && echo $PRETTY_NAME"),
  "wsl2": sys.argv[3] == "yes", "docker": sys.argv[4] == "yes",
  "mpi": sh("mpirun --version | head -1"), "compiler": sh("g++ --version | head -1"),
  "cmake": sh("cmake --version | head -1"), "benchmark_flags": sys.argv[2],
  "repro_flags": "-O2 (build/, no -march=native)",
  "numactl": sh("numactl --hardware 2>&1 | head -3"),
  "binding": {"p<=4": "mpirun --bind-to core --map-by ppr:P:node:PE=T; OMP_PROC_BIND=close OMP_PLACES=cores",
              "p>4": "mpirun --use-hwthread-cpus --bind-to hwthread --map-by ppr:P:node:PE=T; OMP_PLACES=threads (SMT)"},
  "lscpu": lscpu,
}
json.dump(env, open(sys.argv[1], "w"), indent=2)
print("wrote", sys.argv[1])
PY
