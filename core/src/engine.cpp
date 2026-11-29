// engine.cpp: the parallel Monte Carlo engine (option pricing and VaR).
//
// How every run works:
//   1. The N paths are cut into chunks of C paths. Chunk k belongs to MPI rank k % P (ChunkPlan).
//   2. Inside a rank, OpenMP threads take that rank's chunks one at a time (schedule(dynamic, 1)).
//   3. Each chunk writes its statistics into its own slot, so threads never share data or lock.
//   4. The slots are combined across ranks with MPI and rank 0 builds the JSON result.
//
// Only the main thread calls MPI (MPI_THREAD_FUNNELED): all MPI calls are outside OpenMP regions.
#include "mcpar/engine.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

#include "mcpar/blackscholes.hpp"
#include "mcpar/models.hpp"
#include "mcpar/payoffs.hpp"
#include "mcpar/rng_mt.hpp"
#include "mcpar/rng_philox.hpp"
#include "mcpar/sha256.hpp"
#include "mcpar/var.hpp"

using namespace std;

#ifndef MCPAR_FLAGS
#define MCPAR_FLAGS "unknown"
#endif

namespace mcpar {
namespace {

// =============================================================================================
// 1. Random numbers: one generator per OpenMP thread
// =============================================================================================

// Philox (default): the numbers of path i depend only on (seed, i). begin_path(i) is all it
//   needs, so any thread on any rank produces the same numbers for path i -> reproducible.
// mt19937 (baseline for RQ3 only): a classic generator seeded with seed + rank*T + thread. It
//   ignores path ids, so its results change with the number of ranks and threads.
struct ThreadRng {
  bool use_philox;
  PhiloxNormalGen philox;
  MtNormalGen mt;

  ThreadRng(const SimCfg& sim, uint64_t mt_seed)
      : use_philox(sim.rng == RngKind::Philox), philox(sim.seed, sim.normal), mt(mt_seed, sim.normal) {}

  void begin_path(uint64_t path_id) {
    if (use_philox) philox.begin_path(path_id);
  }
  pair<double, double> next_pair() { return use_philox ? philox.next_pair() : mt.next_pair(); }
};

vector<ThreadRng> make_thread_rngs(const SimCfg& sim, int rank, int threads) {
  vector<ThreadRng> rngs;
  rngs.reserve(threads);
  for (int t = 0; t < threads; ++t) rngs.emplace_back(sim, sim.seed + uint64_t(rank) * threads + t);
  return rngs;
}

// =============================================================================================
// 2. Per-chunk result slots and the MPI functions that combine them
// =============================================================================================
// These are templates so that one function works for both accumulator types:
// PriceAcc (option pricing, 9 doubles) and VarAcc (VaR, 7 doubles). Both are plain structs of
// doubles with a merge_in() method, so MPI can send them as arrays of MPI_DOUBLE.

// One slot per chunk, aligned to a 64-byte cache line. Without the padding two threads writing
// neighbouring slots would share a cache line ("false sharing") and slow each other down.
template <class Acc>
struct alignas(64) Padded {
  Acc v{};
};

// Copy the slots into a plain (unpadded) array so MPI can send them back to back.
template <class Acc>
vector<Acc> unpad(const vector<Padded<Acc>>& slots) {
  vector<Acc> out(slots.size());
  for (size_t i = 0; i < slots.size(); ++i) out[i] = slots[i].v;
  return out;
}

// Merge accumulators in the given order (left fold). Folding in chunk-id order gives one fixed
// sequence of floating-point operations, whatever the number of ranks and threads.
template <class Acc>
Acc fold(const vector<Acc>& v) {
  Acc total{};
  for (const Acc& a : v) total.merge_in(a);
  return total;
}

// The custom MPI_Op used by MPI_Reduce in fast mode: inout[i] = merge(in[i], inout[i]).
template <class Acc>
void mpi_merge_fn(void* in, void* inout, int* len, MPI_Datatype* /*type*/) {
  Acc* a = static_cast<Acc*>(in);
  Acc* b = static_cast<Acc*>(inout);
  for (int i = 0; i < *len; ++i) {
    Acc r = a[i];
    r.merge_in(b[i]);
    b[i] = r;
  }
}

// FAST mode: each rank folds its own chunks, then one MPI_Reduce combines the ranks.
// Cheap (one accumulator per rank), but the reduction tree depends on P, so the last bits of
// the result can change with the number of ranks.
template <class Acc>
Acc reduce_fast(const vector<Acc>& local, MPI_Comm comm, double& bytes_sent) {
  const Acc mine = fold(local);
  MPI_Datatype acc_type;  // one Acc = sizeof(Acc)/8 consecutive doubles
  MPI_Type_contiguous(sizeof(Acc) / sizeof(double), MPI_DOUBLE, &acc_type);
  MPI_Type_commit(&acc_type);
  MPI_Op merge_op;
  MPI_Op_create(&mpi_merge_fn<Acc>, /*commutative=*/1, &merge_op);
  Acc total{};
  MPI_Reduce(&mine, &total, 1, acc_type, merge_op, 0, comm);
  MPI_Op_free(&merge_op);
  MPI_Type_free(&acc_type);
  bytes_sent += sizeof(Acc);
  return total;
}

// DETERMINISTIC mode: gather every chunk's accumulator to rank 0 and put them in chunk-id order.
// Rank 0 then folds them in that order, so the result is bitwise identical for any (P, T).
// Returns the chunks in order on rank 0, and an empty vector on the other ranks.
template <class Acc>
vector<Acc> gather_by_chunk(const vector<Acc>& local, const ChunkPlan& plan, MPI_Comm comm, double& bytes_sent) {
  const int D = sizeof(Acc) / sizeof(double);  // doubles per accumulator
  vector<int> counts(plan.nranks), displs(plan.nranks);
  int offset = 0;
  for (int r = 0; r < plan.nranks; ++r) {
    counts[r] = plan.local_count(r) * D;
    displs[r] = offset;
    offset += counts[r];
  }
  vector<Acc> recv(plan.rank == 0 ? plan.n_chunks : 0);
  MPI_Gatherv(local.data(), local.size() * D, MPI_DOUBLE, recv.data(), counts.data(), displs.data(), MPI_DOUBLE, 0,
              comm);
  bytes_sent += local.size() * sizeof(Acc);
  if (plan.rank != 0) return {};

  // recv holds rank 0's chunks, then rank 1's, ...; rank r's j-th chunk is chunk r + j*P.
  vector<Acc> by_chunk(plan.n_chunks);
  for (int r = 0; r < plan.nranks; ++r) {
    const uint64_t first = displs[r] / D;
    for (uint64_t j = 0; j < plan.local_count(r); ++j) by_chunk[r + j * plan.nranks] = recv[first + j];
  }
  return by_chunk;
}

// Combine with the mode chosen in the config (sim.deterministic).
template <class Acc>
Acc combine(const vector<Padded<Acc>>& slots, const ChunkPlan& plan, bool deterministic, MPI_Comm comm,
            double& bytes_sent) {
  if (deterministic) return fold(gather_by_chunk(unpad(slots), plan, comm, bytes_sent));  // empty off rank 0
  return reduce_fast(unpad(slots), comm, bytes_sent);
}

// If rank 0 hit an error (err not empty), every rank throws it together, so no rank is left
// waiting in a later MPI call.
void bcast_error(const string& err, MPI_Comm comm, int rank) {
  int len = rank == 0 ? err.size() : 0;
  MPI_Bcast(&len, 1, MPI_INT, 0, comm);
  if (len == 0) return;
  string msg = err;
  msg.resize(len);
  MPI_Bcast(msg.data(), len, MPI_CHAR, 0, comm);
  throw runtime_error(msg);
}

// Phase times: the slowest rank decides the wall time, so report the maximum over ranks.
vector<double> max_across(const vector<double>& v, MPI_Comm comm) {
  vector<double> out(v.size());
  MPI_Reduce(v.data(), out.data(), v.size(), MPI_DOUBLE, MPI_MAX, 0, comm);
  return out;
}

double sum_across(double v, MPI_Comm comm) {
  double out = 0;
  MPI_Reduce(&v, &out, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
  return out;
}

string mpi_library_version() {
  char buf[MPI_MAX_LIBRARY_VERSION_STRING];
  int len = 0;
  MPI_Get_library_version(buf, &len);
  const string s(buf, len);
  const size_t cut = s.find_first_of("\r\n,");
  return cut == string::npos ? s : s.substr(0, cut);
}

// =============================================================================================
// 3. Option pricing
// =============================================================================================

// Simulate paths [b, e) of one chunk and add their payoffs to acc.
// z is scratch space for the normals of one path (path-dependent options only).
void price_chunk(const PayoffParams& p, bool antithetic, ThreadRng& rng, uint64_t b, uint64_t e, PriceAcc& acc,
                 vector<double>& z) {
  const int m = p.steps;
  for (uint64_t i = b; i < e; ++i) {
    rng.begin_path(i);
    Eval a{}, mirror{};  // payoff of Z, and of -Z for the antithetic partner
    if (p.type == OptionType::European) {
      const double z0 = rng.next_pair().first;  // European: one normal is enough
      a = eval_european(p, z0);
      if (antithetic) mirror = eval_european(p, -z0);
    } else {
      for (int j = 0; j < m; j += 2) {  // Asian/barrier: m normals, two per generator call
        const auto pr = rng.next_pair();
        z[j] = pr.first;
        if (j + 1 < m) z[j + 1] = pr.second;
      }
      a = eval_path(p, z.data(), m, +1.0);
      if (antithetic) mirror = eval_path(p, z.data(), m, -1.0);
    }
    if (antithetic) {  // one i.i.d. unit = the pair average
      acc.plain.push(a.y);
      acc.plain.push(mirror.y);
      acc.unit.push(0.5 * (a.x + mirror.x), 0.5 * (a.y + mirror.y));
    } else {
      acc.plain.push(a.y);
      acc.unit.push(a.x, a.y);
    }
  }
}

// Exact or reference price to compare against, if one exists (null otherwise).
json reference_for(const Config& c, const PriceEstimate& est) {
  const auto& m = c.model;
  const auto& o = c.option;
  double ref = nan("");
  string method;
  switch (o.type) {
    case OptionType::European:
      ref = bs_price(m.s0, o.strike, m.r, m.sigma, m.T, o.style);
      method = "black_scholes";
      break;
    case OptionType::Asian:
      if (o.average == AsianAverage::Geometric) {
        ref = geometric_asian_price(m.s0, o.strike, m.r, m.sigma, m.T, o.steps, o.style);
        method = "geometric_asian_closed_form";
      }
      break;
    case OptionType::Barrier: {
      const double bshift = bgk_shifted_barrier_down(*o.barrier, m.sigma, m.T, o.steps);
      ref = down_and_out_call_continuous(m.s0, o.strike, bshift, m.r, m.sigma, m.T);
      method = "continuous_doc_with_bgk_shift (approximate for discrete monitoring)";
      break;
    }
  }
  if (isnan(ref)) return nullptr;
  json r = {{"method", method}, {"value", ref}, {"abs_error", fabs(est.estimate - ref)}};
  r["z_score"] = est.std_error > 0 ? (est.estimate - ref) / est.std_error : 0.0;
  return r;
}

// Convergence curve for free: running estimate after the first K chunks (deterministic mode
// only, because it needs the chunks in order). K is spaced geometrically.
json convergence_curve(const vector<PriceAcc>& by_chunk, int points, bool control_variate, double control_mean) {
  json conv = json::array();
  const size_t K = by_chunk.size();
  vector<size_t> marks;
  for (int i = 0; i < points; ++i) {
    const double f = points == 1 ? 1.0 : double(i) / (points - 1);
    const size_t kk = clamp<size_t>(llround(pow(double(K), f)), 1, K);
    if (marks.empty() || kk > marks.back()) marks.push_back(kk);
  }
  PriceAcc running{};
  size_t done = 0;
  for (size_t mk : marks) {
    for (; done < mk; ++done) running.merge_in(by_chunk[done]);
    const PriceEstimate e = finalize_price(running, control_variate, control_mean);
    conv.push_back({{"paths", running.plain.n}, {"estimate", e.estimate}, {"std_error", e.std_error}});
  }
  return conv;
}

json run_price(const Config& cfg, const RunContext& ctx) {
  MPI_Barrier(ctx.comm);
  const double t0 = MPI_Wtime();

  // --- Setup: which chunks this rank owns, one slot per chunk, one generator per thread.
  const SimCfg& sim = cfg.sim;
  const bool anti = sim.antithetic;
  const uint64_t n_units = anti ? sim.paths / 2 : sim.paths;  // antithetic: a unit is a pair
  const ChunkPlan plan(n_units, sim.chunk_size, ctx.rank, ctx.nranks);
  const PayoffParams pp = PayoffParams::from(cfg);
  vector<Padded<PriceAcc>> slots(plan.local_count());
  vector<ThreadRng> rngs = make_thread_rngs(sim, ctx.rank, ctx.threads);
  const double t1 = MPI_Wtime();

  // --- Simulate: OpenMP threads share this rank's chunks dynamically.
  const int64_t nlocal = plan.local_count();
#pragma omp parallel
  {
    vector<double> z(pp.steps + 1);
    ThreadRng& rng = rngs[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 1)
    for (int64_t j = 0; j < nlocal; ++j) {
      const uint64_t k = plan.chunk_id(j);  // global chunk id of this rank's j-th chunk
      price_chunk(pp, anti, rng, plan.begin(k), plan.end(k), slots[j].v, z);
    }
  }
  const double t2 = MPI_Wtime();

  // --- Combine across ranks (rank 0 gets the total).
  double bytes_sent = 0;
  PriceAcc total{};
  vector<PriceAcc> by_chunk;  // deterministic mode only, rank 0 only
  if (sim.deterministic) {
    by_chunk = gather_by_chunk(unpad(slots), plan, ctx.comm, bytes_sent);
    if (ctx.rank == 0) total = fold(by_chunk);
  } else {
    total = reduce_fast(unpad(slots), ctx.comm, bytes_sent);
  }
  const double t3 = MPI_Wtime();

  const vector<double> tmax = max_across({t3 - t0, t1 - t0, t2 - t1, t3 - t2}, ctx.comm);
  const double bytes = sum_across(bytes_sent, ctx.comm);
  if (ctx.rank != 0) return json::object();

  // --- Rank 0: estimate, standard error and the JSON result.
  const PriceEstimate est = finalize_price(total, sim.control_variate, pp.control_mean);
  json out;
  out["status"] = "ok";
  out["task"] = "price";
  out["estimate"] = est.estimate;
  out["std_error"] = est.std_error;
  out["ci95"] = {est.estimate - 1.959963984540054 * est.std_error, est.estimate + 1.959963984540054 * est.std_error};
  out["reference"] = reference_for(cfg, est);
  json applied = json::array();
  if (anti) applied.push_back("antithetic");
  if (sim.control_variate) applied.push_back("control_variate");
  out["variance_reduction"] = {{"applied", applied}, {"vrf", est.vrf}, {"var_plain_per_eval", est.var_plain}};
  if (sim.control_variate) {
    out["variance_reduction"]["beta"] = est.beta;
    out["variance_reduction"]["rho2"] = est.rho2;
    out["variance_reduction"]["control_mean"] = pp.control_mean;
  }
  out["paths_used"] = total.plain.n;
  out["units"] = total.unit.n;
  const bool want_curve = sim.deterministic && cfg.convergence_points > 0 && !by_chunk.empty();
  out["convergence"] = want_curve ? convergence_curve(by_chunk, cfg.convergence_points, sim.control_variate,
                                                      pp.control_mean)
                                  : json::array();
  out["parallel"] = {{"ranks", ctx.nranks},
                     {"threads_per_rank", ctx.threads},
                     {"chunks", plan.n_chunks},
                     {"chunk_size", sim.chunk_size},
                     {"reduction", sim.deterministic ? "deterministic" : "fast"},
                     {"comm_bytes", bytes}};
  out["timing"] = {{"total_s", tmax[0]}, {"setup_s", tmax[1]}, {"simulate_s", tmax[2]}, {"reduce_s", tmax[3]}};

  // Fingerprint of the result: equal hashes mean bitwise-equal results.
  Sha256 h;
  h.update_double(est.estimate);
  h.update_double(est.std_error);
  h.update(&total, sizeof total);
  out["reproducibility"] = {{"seed", sim.seed},
                            {"rng", to_string(sim.rng)},
                            {"normal", to_string(sim.normal)},
                            {"deterministic", sim.deterministic},
                            {"result_hash", "sha256:" + h.hex()}};
  out["model"] = cfg.raw.value("model", json::object());
  out["option"] = cfg.raw.value("option", json::object());
  return out;
}

// =============================================================================================
// 4. Value at Risk (VaR) and Expected Shortfall (ES) without a global sort
// =============================================================================================

// Per-chunk statistics of the simulated losses.
struct VarAcc {
  Welford w;                                      // mean and variance of the losses
  double mn = numeric_limits<double>::infinity();  // smallest loss
  double mx = -numeric_limits<double>::infinity(); // largest loss
  double tail_n = 0, tail_sum = 0;                // count and sum of losses above the histogram

  void add(double loss) {
    w.push(loss);
    mn = min(mn, loss);
    mx = max(mx, loss);
  }
  void add_tail(double loss) {
    tail_n += 1;
    tail_sum += loss;
  }
  void merge_in(const VarAcc& o) {
    w = Welford::merge(w, o.w);
    mn = min(mn, o.mn);
    mx = max(mx, o.mx);
    tail_n += o.tail_n;
    tail_sum += o.tail_sum;
  }
};

// Portfolio of M correlated GBM assets. loss(i) = V0 - V_h for path i.
struct LossModel {
  size_t m = 0;                              // number of assets
  vector<double> chol, drift, vol, value0;   // value0[a] = weight_a * S0_a
  double v0 = 0;                             // portfolio value today

  explicit LossModel(const VarCfg& v) : m(v.assets.size()), chol(cholesky(v.correlation)) {
    for (size_t a = 0; a < m; ++a) {
      const auto& as = v.assets[a];
      drift.push_back((as.mu - 0.5 * as.sigma * as.sigma) * v.horizon);
      vol.push_back(as.sigma * sqrt(v.horizon));
      value0.push_back(v.weights[a] * as.s0);
      v0 += value0.back();
    }
  }

  // eps must hold m+1 doubles. Correlated normals are chol * (independent normals).
  double loss(ThreadRng& rng, uint64_t i, double* eps) const {
    rng.begin_path(i);
    for (size_t b = 0; b < m; b += 2) {
      const auto pr = rng.next_pair();
      eps[b] = pr.first;
      eps[b + 1] = pr.second;
    }
    double vh = 0;
    for (size_t a = 0; a < m; ++a) {
      double z = 0;
      for (size_t k = 0; k <= a; ++k) z += chol[a * m + k] * eps[k];
      vh += value0[a] * exp(drift[a] + vol[a] * z);
    }
    return v0 - vh;
  }
};

// Add up the per-thread histograms of this rank, then sum all ranks' histograms on rank 0.
// Counts are integers, so the sum is exact. Returns the global histogram on rank 0.
vector<uint64_t> reduce_histograms(const vector<vector<uint64_t>>& per_thread, size_t size, MPI_Comm comm, int rank,
                                   double& bytes_sent) {
  vector<uint64_t> local(size, 0), global(rank == 0 ? size : 0, 0);
  for (const auto& h : per_thread)
    for (size_t i = 0; i < size; ++i) local[i] += h[i];
  MPI_Reduce(local.data(), global.data(), size, MPI_UINT64_T, MPI_SUM, 0, comm);
  bytes_sent += size * sizeof(uint64_t);
  return global;
}

// Optional check for small N: gather every loss to rank 0, sort, and compare with the estimate.
json exact_reference(const vector<double>& local_losses, const ChunkPlan& plan, uint64_t chunk_size,
                     uint64_t total_paths, double confidence, double var_est, double es_est, double bin_width,
                     MPI_Comm comm) {
  // Copy this rank's losses into one array (the last chunk may be shorter than chunk_size).
  vector<double> compact;
  compact.reserve(total_paths / plan.nranks + chunk_size);
  for (uint64_t j = 0; j < plan.local_count(); ++j) {
    const uint64_t k = plan.chunk_id(j);
    const auto first = local_losses.begin() + j * chunk_size;
    compact.insert(compact.end(), first, first + (plan.end(k) - plan.begin(k)));
  }
  int cnt = compact.size();
  vector<int> counts(plan.nranks), displs(plan.nranks);
  MPI_Gather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
  int total = 0;
  for (int r = 0; r < plan.nranks; ++r) {
    displs[r] = total;
    total += counts[r];
  }
  vector<double> all(plan.rank == 0 ? total : 0);
  MPI_Gatherv(compact.data(), cnt, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, comm);
  if (plan.rank != 0) return nullptr;

  sort(all.begin(), all.end());
  const size_t idx = size_t(ceil(confidence * double(all.size()))) - 1;
  double tail = 0;
  for (size_t i = idx; i < all.size(); ++i) tail += all[i];
  const double exact_var = all[idx];
  const double exact_es = tail / double(all.size() - idx);
  return {{"var", exact_var},
          {"es", exact_es},
          {"abs_error_var", fabs(var_est - exact_var)},
          {"abs_error_es", fabs(es_est - exact_es)},
          {"error_in_bin_widths", fabs(var_est - exact_var) / bin_width}};
}

json run_var(const Config& cfg, const RunContext& ctx) {
  MPI_Barrier(ctx.comm);
  const double t0 = MPI_Wtime();
  const SimCfg& sim = cfg.sim;
  const VarCfg& vc = *cfg.var;
  const LossModel lm(vc);
  vector<ThreadRng> rngs = make_thread_rngs(sim, ctx.rank, ctx.threads);
  const size_t B = vc.bins;
  const size_t H = B + 2;  // histogram = underflow bin + B bins + overflow bin
  double bytes_sent = 0;
  string err;

  // ---- Step 0: pilot run on a few paths to choose the histogram range mean +- 8 sd.
  //      Always folded deterministically, so the range is identical for any (P, T).
  const uint64_t n_pilot = min<uint64_t>(vc.pilot_paths, sim.paths);
  const ChunkPlan pilot_plan(n_pilot, sim.chunk_size, ctx.rank, ctx.nranks);
  vector<Padded<VarAcc>> pslots(pilot_plan.local_count());
  const int64_t n_pilot_local = pilot_plan.local_count();
#pragma omp parallel
  {
    vector<double> eps(lm.m + 2);
    ThreadRng& rng = rngs[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 1)
    for (int64_t j = 0; j < n_pilot_local; ++j) {
      const uint64_t k = pilot_plan.chunk_id(j);
      for (uint64_t i = pilot_plan.begin(k); i < pilot_plan.end(k); ++i) pslots[j].v.add(lm.loss(rng, i, eps.data()));
    }
  }
  const VarAcc pilot = combine(pslots, pilot_plan, /*deterministic=*/true, ctx.comm, bytes_sent);
  double range[2] = {0, 0};
  if (ctx.rank == 0) {
    const double sd = sqrt(pilot.w.variance());
    double lo = pilot.w.mean - 8.0 * sd, hi = pilot.w.mean + 8.0 * sd;
    bool long_only = true;
    for (double w : vc.weights) long_only = long_only && w >= 0;
    if (long_only) hi = min(hi, lm.v0);  // a long-only portfolio can never lose more than V0
    if (!(hi > lo)) {                    // zero volatility: give the histogram a tiny width
      const double eps = 1e-9 * (fabs(pilot.w.mean) + 1.0);
      lo = pilot.w.mean - eps;
      hi = pilot.w.mean + eps;
    }
    range[0] = lo;
    range[1] = hi;
  }
  MPI_Bcast(range, 2, MPI_DOUBLE, 0, ctx.comm);
  const HistSpec coarse{range[0], range[1], vc.bins};
  const double t1 = MPI_Wtime();

  // ---- Step 1: main pass. Every thread counts losses into its own coarse histogram.
  const ChunkPlan plan(sim.paths, sim.chunk_size, ctx.rank, ctx.nranks);
  vector<Padded<VarAcc>> slots(plan.local_count());
  vector<vector<uint64_t>> thread_hist(ctx.threads, vector<uint64_t>(H, 0));
  vector<double> local_losses;  // only kept for the optional exact check
  if (vc.exact_reference) local_losses.resize(plan.local_count() * sim.chunk_size);
  const int64_t nlocal = plan.local_count();
#pragma omp parallel
  {
    vector<double> eps(lm.m + 2);
    const int tid = omp_get_thread_num();
    ThreadRng& rng = rngs[tid];
    vector<uint64_t>& hist = thread_hist[tid];
#pragma omp for schedule(dynamic, 1)
    for (int64_t j = 0; j < nlocal; ++j) {
      const uint64_t k = plan.chunk_id(j);
      VarAcc& a = slots[j].v;
      for (uint64_t i = plan.begin(k); i < plan.end(k); ++i) {
        const double l = lm.loss(rng, i, eps.data());
        ++hist[coarse.index(l)];
        a.add(l);
        if (l >= coarse.hi) a.add_tail(l);
        if (vc.exact_reference) local_losses[j * sim.chunk_size + (i - plan.begin(k))] = l;
      }
    }
  }
  const double t2 = MPI_Wtime();
  const vector<uint64_t> ghist = reduce_histograms(thread_hist, H, ctx.comm, ctx.rank, bytes_sent);
  const VarAcc main_acc = combine(slots, plan, sim.deterministic, ctx.comm, bytes_sent);

  // ---- Step 2: rank 0 finds the coarse bin that contains the alpha-quantile (count alpha*N).
  const double n = sim.paths;
  const double target = vc.confidence * n;
  QuantileLocation cq;
  double fine_range[2] = {0, 0};
  if (ctx.rank == 0) {
    try {
      cq = locate_quantile(coarse, ghist, target);
      fine_range[0] = coarse.bin_lo(cq.bin);
      fine_range[1] = fine_range[0] + coarse.width();
    } catch (const exception& ex) {
      err = ex.what();
    }
  }
  bcast_error(err, ctx.comm, ctx.rank);
  const double t3 = MPI_Wtime();

  // ---- Step 3 (refine): re-simulate the SAME path ids (possible only with Philox) and count
  //      only the losses inside that one bin, split into B finer bins.
  double var_est = 0, es_est = 0, quant_width = coarse.width();
  vector<uint64_t> gfine;
  HistSpec fine{};
  if (vc.refine) {
    MPI_Bcast(fine_range, 2, MPI_DOUBLE, 0, ctx.comm);
    fine = HistSpec{fine_range[0], fine_range[1], vc.bins};
    vector<Padded<VarAcc>> rslots(plan.local_count());
    vector<vector<uint64_t>> thread_fine(ctx.threads, vector<uint64_t>(H, 0));
#pragma omp parallel
    {
      vector<double> eps(lm.m + 2);
      const int tid = omp_get_thread_num();
      ThreadRng& rng = rngs[tid];
      vector<uint64_t>& hist = thread_fine[tid];
#pragma omp for schedule(dynamic, 1)
      for (int64_t j = 0; j < nlocal; ++j) {
        const uint64_t k = plan.chunk_id(j);
        for (uint64_t i = plan.begin(k); i < plan.end(k); ++i) {
          const double l = lm.loss(rng, i, eps.data());
          if (l >= fine.lo && l < fine.hi) ++hist[fine.index(l)];
          if (l >= fine.hi) rslots[j].v.add_tail(l);
        }
      }
    }
    gfine = reduce_histograms(thread_fine, H, ctx.comm, ctx.rank, bytes_sent);
    const VarAcc refine_acc = combine(rslots, plan, sim.deterministic, ctx.comm, bytes_sent);
    if (ctx.rank == 0) {
      try {
        const QuantileLocation fq = locate_quantile(fine, gfine, target, cq.below);
        var_est = fq.value;
        es_est = expected_shortfall(fine, gfine, fq, target, refine_acc.tail_n, refine_acc.tail_sum);
        quant_width = fine.width();
      } catch (const exception& ex) {
        err = string("refinement failed: ") + ex.what();
      }
    }
    bcast_error(err, ctx.comm, ctx.rank);
  } else if (ctx.rank == 0) {  // no refinement: answer from the coarse histogram
    var_est = cq.value;
    es_est = expected_shortfall(coarse, ghist, cq, target, main_acc.tail_n, main_acc.tail_sum);
  }
  const double t4 = MPI_Wtime();

  // ---- Step 4 (optional): exact answer by sorting all losses, to measure the histogram error.
  json exact = nullptr;
  if (vc.exact_reference)
    exact = exact_reference(local_losses, plan, sim.chunk_size, sim.paths, vc.confidence, var_est, es_est,
                            quant_width, ctx.comm);
  const double t5 = MPI_Wtime();

  const vector<double> tmax = max_across({t5 - t0, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4}, ctx.comm);
  const double bytes = sum_across(bytes_sent, ctx.comm);
  if (ctx.rank != 0) return json::object();

  // ---- Rank 0: confidence interval and the JSON result.
  const double density = cq.in_bin / (n * coarse.width());
  const double half = quantile_ci_halfwidth(vc.confidence, n, density);
  json out;
  out["status"] = "ok";
  out["task"] = "var";
  out["var"] = var_est;
  out["es"] = es_est;
  out["confidence"] = vc.confidence;
  out["horizon"] = vc.horizon;
  out["ci95"] = {var_est - half, var_est + half};
  out["portfolio_value"] = lm.v0;
  out["paths_used"] = n;
  out["histogram"] = {{"bins", vc.bins},
                      {"range", {coarse.lo, coarse.hi}},
                      {"coarse_bin_width", coarse.width()},
                      {"refined", vc.refine},
                      {"fine_bin_width", vc.refine ? fine.width() : coarse.width()},
                      {"quantization_bound", quant_width},
                      {"underflow", ghist[0]},
                      {"overflow", ghist[B + 1]}};
  out["loss_stats"] = {{"mean", main_acc.w.mean},
                       {"std", sqrt(main_acc.w.variance())},
                       {"min", main_acc.mn},
                       {"max", main_acc.mx},
                       {"pilot_paths", n_pilot}};
  if (vc.assets.size() == 1) {  // single asset: compare with the closed-form lognormal VaR
    const auto& a = vc.assets[0];
    const AnalyticVar av = single_asset_var(vc.weights[0], a.s0, a.mu, a.sigma, vc.horizon, vc.confidence);
    out["reference"] = {{"method", "analytic_lognormal"},
                        {"var", av.var},
                        {"es", av.es},
                        {"abs_error_var", fabs(var_est - av.var)},
                        {"abs_error_es", fabs(es_est - av.es)},
                        {"within_ci", fabs(var_est - av.var) <= half}};
  } else {
    out["reference"] = nullptr;
  }
  out["exact"] = exact;
  out["parallel"] = {{"ranks", ctx.nranks},
                     {"threads_per_rank", ctx.threads},
                     {"chunks", plan.n_chunks},
                     {"chunk_size", sim.chunk_size},
                     {"reduction", sim.deterministic ? "deterministic" : "fast"},
                     {"comm_bytes", bytes},
                     {"histogram_bytes_per_rank", double(H * sizeof(uint64_t))}};
  out["timing"] = {{"total_s", tmax[0]}, {"pilot_s", tmax[1]}, {"simulate_s", tmax[2]},
                   {"reduce_s", tmax[3]}, {"refine_s", tmax[4]}, {"exact_s", tmax[5]}};
  Sha256 h;
  h.update_double(var_est);
  h.update_double(es_est);
  h.update(ghist.data(), ghist.size() * sizeof(uint64_t));
  if (!gfine.empty()) h.update(gfine.data(), gfine.size() * sizeof(uint64_t));
  out["reproducibility"] = {{"seed", sim.seed},
                            {"rng", to_string(sim.rng)},
                            {"normal", to_string(sim.normal)},
                            {"deterministic", sim.deterministic},
                            {"result_hash", "sha256:" + h.hex()}};
  return out;
}

}  // namespace

// =============================================================================================
// 5. Public functions (declared in engine.hpp)
// =============================================================================================

// Turn a merged accumulator into the estimate and its standard error.
PriceEstimate finalize_price(const PriceAcc& acc, bool control_variate, double control_mean) {
  PriceEstimate e;
  const BiWelford& u = acc.unit;
  e.var_plain = acc.plain.variance();
  if (u.n < 1) return e;
  if (control_variate) {  // mu = mean(Y) - beta * (mean(X) - E[X]),  SE^2 = Var(Y)(1 - rho^2)/n
    e.beta = u.beta();
    e.rho2 = u.rho2();
    e.estimate = u.my - e.beta * (u.mx - control_mean);
    e.std_error = u.n > 1 ? sqrt(u.var_y() * (1.0 - e.rho2) / u.n) : 0.0;
  } else {
    e.estimate = u.my;
    e.std_error = u.n > 1 ? sqrt(u.var_y() / u.n) : 0.0;
  }
  // Variance-reduction factor: plain SE^2 at the same number of payoff evaluations / our SE^2.
  const double plain_se2 = acc.plain.n > 0 ? e.var_plain / acc.plain.n : 0.0;
  e.vrf = e.std_error > 0 ? plain_se2 / (e.std_error * e.std_error) : 1.0;
  return e;
}

json environment_info(const RunContext& ctx) {
  json env;
  env["mpi"] = mpi_library_version();
  env["compiler"] = string("g++ ") + __VERSION__;
  env["flags"] = MCPAR_FLAGS;
  env["omp_max_threads"] = ctx.threads;
  const char* bind = getenv("OMP_PROC_BIND");
  const char* places = getenv("OMP_PLACES");
  env["omp_proc_bind"] = bind ? bind : "";
  env["omp_places"] = places ? places : "";
  return env;
}

json run_task(const Config& cfg, const RunContext& ctx) {
  json out = cfg.task == Task::Price ? run_price(cfg, ctx) : run_var(cfg, ctx);
  if (ctx.rank == 0) out["environment"] = environment_info(ctx);
  return out;
}

}  // namespace mcpar
