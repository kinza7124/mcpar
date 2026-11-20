FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake make git ca-certificates \
      openmpi-bin libopenmpi-dev numactl \
      nlohmann-json3-dev catch2 \
      python3 python3-pip python3-venv python3-numpy python3-scipy \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (preferred over OMPI_ALLOW_RUN_AS_ROOT, spec section 14)
RUN useradd -m -s /bin/bash mc
USER mc
WORKDIR /home/mc/mcpar

RUN python3 -m venv /home/mc/.venvs/mcpar && \
    /home/mc/.venvs/mcpar/bin/pip install --no-cache-dir "mcp[cli]>=1.2" pytest pytest-asyncio numpy scipy

COPY --chown=mc:mc . .
RUN make build
ENV MCPAR_BIN=/home/mc/mcpar/build/cli/mcpricer \
    OMPI_MCA_rmaps_base_oversubscribe=1

CMD ["mpirun", "-np", "2", "--bind-to", "none", "./build/hello"]
