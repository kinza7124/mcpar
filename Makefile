# Convenience wrapper around CMake. Run inside Linux / WSL2 / Docker.
BUILD      ?= build
BUILD_SAN  ?= build-asan
BUILD_NAT  ?= build-native
JOBS       ?= $(shell nproc)
VENV       ?= $(HOME)/.venvs/mcpar
PY         ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)

.PHONY: all build native test test-mcp sanitize bench-smoke docker-build docker-test clean

all: build

build:
	cmake -S . -B $(BUILD) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD) -j $(JOBS)

# -O3 -march=native build used for performance benchmarks (never for reproducibility tests)
native:
	cmake -S . -B $(BUILD_NAT) -DCMAKE_BUILD_TYPE=Release -DMCPAR_NATIVE=ON -DMCPAR_BUILD_TESTS=OFF
	cmake --build $(BUILD_NAT) -j $(JOBS)

test: build
	cd $(BUILD) && ctest --output-on-failure -j 2

test-mcp: build
	cd mcp-server && MCPAR_BIN=$(abspath $(BUILD))/cli/mcpricer $(PY) -m pytest -q tests

# AddressSanitizer + UBSan, single rank (spec section 13)
sanitize:
	cmake -S . -B $(BUILD_SAN) -DCMAKE_BUILD_TYPE=Debug -DMCPAR_SANITIZE=address,undefined
	cmake --build $(BUILD_SAN) -j $(JOBS)
	cd $(BUILD_SAN) && ASAN_OPTIONS=detect_leaks=0 ctest --output-on-failure -L unit

bench-smoke: build
	MCPAR_BIN=$(abspath $(BUILD))/cli/mcpricer bench/run_smoke.sh

docker-build:
	docker build -t mcpar:latest .

docker-test: docker-build
	docker run --rm mcpar:latest make test

clean:
	rm -rf $(BUILD) $(BUILD_SAN) $(BUILD_NAT)
