#pragma once
// Hybrid MPI + OpenMP Monte Carlo driver (spec section 6).
#include <cstdint>
#include <vector>

#include <mpi.h>

#include "mcpar/config.hpp"
#include "mcpar/stats.hpp"

namespace mcpar {

struct RunContext {
  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0;
  int nranks = 1;
  int threads = 1;
};

/// Static cyclic decomposition: chunk k covers units [k*C, min((k+1)*C, n)); rank r owns k = r, r+P, ...
struct ChunkPlan {
  std::uint64_t n_units = 0, chunk_size = 1, n_chunks = 0;
  int rank = 0, nranks = 1;

  ChunkPlan(std::uint64_t n, std::uint64_t c, int r, int p)
      : n_units(n), chunk_size(c), n_chunks((n + c - 1) / c), rank(r), nranks(p) {}
  std::uint64_t local_count(int r) const noexcept {
    const auto ur = static_cast<std::uint64_t>(r);
    return ur < n_chunks ? (n_chunks - 1 - ur) / static_cast<std::uint64_t>(nranks) + 1 : 0;
  }
  std::uint64_t local_count() const noexcept { return local_count(rank); }
  std::uint64_t chunk_id(std::uint64_t local_j) const noexcept {
    return static_cast<std::uint64_t>(rank) + local_j * static_cast<std::uint64_t>(nranks);
  }
  std::uint64_t begin(std::uint64_t k) const noexcept { return k * chunk_size; }
  std::uint64_t end(std::uint64_t k) const noexcept {
    const std::uint64_t e = (k + 1) * chunk_size;
    return e < n_units ? e : n_units;
  }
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
/// Throws std::runtime_error (identically on all ranks) for runtime failures.
json run_task(const Config& cfg, const RunContext& ctx);

/// Build/library information embedded into results.
json environment_info(const RunContext& ctx);

}  // namespace mcpar
