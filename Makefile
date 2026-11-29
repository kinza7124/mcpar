# Short commands for building, testing and demonstrating mcpar. Run them in Ubuntu (or WSL2 Ubuntu).
# Everything is created inside this folder (build/, build-native/, .venv/), so with the repo on the
# E: drive nothing is written to C:.
BUILD     ?= build
BUILD_NAT ?= build-native
JOBS      ?= $(shell nproc)
PY        ?= $(if $(wildcard .venv/bin/python),$(CURDIR)/.venv/bin/python,python3)
NP        ?= 2
THREADS   ?= 2

.PHONY: all setup build native test test-mcp demo mcp-demo sanitize bench-smoke paper clean

all: build

# One-time setup: apt packages (if missing) + Python venv in .venv/ + build + tests
setup:
	./setup.sh

build:
	cmake -S . -B $(BUILD) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD) -j $(JOBS)

# -O3 -march=native build used for the performance benchmarks
native:
	cmake -S . -B $(BUILD_NAT) -DCMAKE_BUILD_TYPE=Release -DMCPAR_NATIVE=ON -DMCPAR_BUILD_TESTS=OFF
	cmake --build $(BUILD_NAT) -j $(JOBS)

test: build
	cd $(BUILD) && ctest --output-on-failure -j 2

test-mcp: build
	cd mcp-server && MCPAR_BIN=$(abspath $(BUILD))/cli/mcpricer $(PY) -m pytest -q tests

# Viva demo: price one option, then show that changing ranks x threads keeps the same result hash
demo: build
	mpirun -np $(NP) --bind-to none ./$(BUILD)/cli/mcpricer --config examples/european.json --threads $(THREADS)
	@for split in "1 4" "2 2" "4 1"; do set -- $$split; \
	  printf "ranks=%s threads=%s  " $$1 $$2; \
	  mpirun -np $$1 --bind-to none --oversubscribe ./$(BUILD)/cli/mcpricer --config examples/european.json \
	    --threads $$2 -q | $(PY) -c 'import json,sys; r=json.load(sys.stdin); print("estimate=%.6f" % r["estimate"], r["reproducibility"]["result_hash"])'; \
	done

# Scripted MCP session: starts the MCP server over stdio and calls its tools (writes docs/demo.md)
mcp-demo: build
	MCPAR_BIN=$(abspath $(BUILD))/cli/mcpricer $(PY) mcp-server/demo_client.py

# AddressSanitizer + UndefinedBehaviorSanitizer on the unit tests (single rank)
sanitize:
	cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
	  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
	cmake --build build-asan -j $(JOBS)
	cd build-asan && ASAN_OPTIONS=detect_leaks=0 ctest --output-on-failure -L unit

bench-smoke: build
	PY=$(PY) MCPAR_BIN=$(abspath $(BUILD))/cli/mcpricer bench/run_smoke.sh

paper:
	cd report/ieee && $(PY) make_figures.py && pdflatex -interaction=batchmode mcpar && bibtex -terse mcpar \
	  && pdflatex -interaction=batchmode mcpar && pdflatex -interaction=batchmode mcpar

clean:
	rm -rf $(BUILD) $(BUILD_NAT) build-asan
