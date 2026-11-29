#pragma once
// Hybrid MPI + OpenMP Monte Carlo driver (spec section 6).
#include <algorithm>
#include <cstdint>
#include <vector>

#include <mpi.h>

#include "mcpar/config.hpp"
#include "mcpar/stats.hpp"

using namespace std;

namespace mcpar {

struct RunContext {
  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0;
  int nranks = 1;
  int threads = 1;
};

// How the work is split (static cyclic decomposition).
//   - The n paths are cut into chunks of C paths: chunk k = paths [k*C, min((k+1)*C, n)).
//   - Chunk k belongs to rank k % P, so rank r owns chunks r, r+P, r+2P, ...
// Example: n = 10 chunks, P = 3 ranks -> rank 0: 0,3,6,9   rank 1: 1,4,7   rank 2: 2,5,8.
// Every rank can compute this by itself, so no communication is needed to share out the work.
struct ChunkPlan {
  uint64_t n_units = 0, chunk_size = 1, n_chunks = 0;
  int rank = 0, nranks = 1;

  ChunkPlan(uint64_t n, uint64_t c, int r, int p)
      : n_units(n), chunk_size(c), n_chunks((n + c - 1) / c), rank(r), nranks(p) {}

  // Number of chunks owned by rank r: how many of r, r+P, r+2P, ... are below n_chunks.
  uint64_t local_count(int r) const { return uint64_t(r) < n_chunks ? (n_chunks - 1 - r) / nranks + 1 : 0; }
  uint64_t local_count() const { return local_count(rank); }

  // Global id of this rank's j-th chunk.
  uint64_t chunk_id(uint64_t j) const { return rank + j * nranks; }

  // First and one-past-last path of chunk k (the last chunk may be shorter).
  uint64_t begin(uint64_t k) const { return k * chunk_size; }
  uint64_t end(uint64_t k) const { return min((k + 1) * chunk_size, n_units); }
};

/// Final estimator from a merged accumulator (pure function, no MPI).
struct PriceEstimate {
  double estimate = 0, std_error = 0;
  double beta = 0, rho2 = 0;
  double var_plain = 0;  // variance of one plain payoff evaluation
  double vrf = 1;        // (Var_plain / n_eval) / std_error^2 at equal payoff-evaluation count
};
PriceEstimate finalize_price(const PriceAcc& acc, bool control_variate, double control_mean);

/// Run a configured task. Collective over ctx.comm; the returned JSON is complete on rank 0 only.
/// Throws runtime_error (identically on all ranks) for runtime failures.
json run_task(const Config& cfg, const RunContext& ctx);

/// Build/library information embedded into results.
json environment_info(const RunContext& ctx);

}  // namespace mcpar
