#include "mcpar/engine.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include "mcpar/blackscholes.hpp"
#include "mcpar/models.hpp"
#include "mcpar/payoffs.hpp"
#include "mcpar/rng_mt.hpp"
#include "mcpar/rng_philox.hpp"
#include "mcpar/sha256.hpp"
#include "mcpar/var.hpp"

#ifndef MCPAR_FLAGS
#define MCPAR_FLAGS "unknown"
#endif

namespace mcpar {
namespace {

// ---------------------------------------------------------------------------------------------
// Generic helpers: padded per-chunk slots, MPI reductions over flat structs of doubles.
// ---------------------------------------------------------------------------------------------

template <class Acc>
struct alignas(64) Padded {
  Acc v{};
};

template <class Acc>
constexpr int doubles_of() {
  static_assert(sizeof(Acc) % sizeof(double) == 0);
  return static_cast<int>(sizeof(Acc) / sizeof(double));
}

template <class Acc>
void mpi_merge_fn(void* in, void* inout, int* len, MPI_Datatype* /*dt*/) {
  auto* a = static_cast<Acc*>(in);
  auto* b = static_cast<Acc*>(inout);
  for (int i = 0; i < *len; ++i) {
    Acc r = a[i];
    r.merge_in(b[i]);
    b[i] = r;
  }
}

struct CommStats {
  double bytes_sent = 0;  // payload bytes this rank contributed to collectives
};

/// Fast mode: local fold in any order, then MPI_Reduce with a custom commutative MPI_Op.
template <class Acc>
Acc reduce_fast(const std::vector<Acc>& local, MPI_Comm comm, CommStats& cs) {
  Acc mine{};
  for (const auto& a : local) mine.merge_in(a);
  MPI_Datatype t;
  MPI_Type_contiguous(doubles_of<Acc>(), MPI_DOUBLE, &t);
  MPI_Type_commit(&t);
  MPI_Op op;
  MPI_Op_create(&mpi_merge_fn<Acc>, /*commute=*/1, &op);
  Acc total{};
  MPI_Reduce(&mine, &total, 1, t, op, 0, comm);
  MPI_Op_free(&op);
  MPI_Type_free(&t);
  cs.bytes_sent += sizeof(Acc);
  return total;
}

/// Deterministic mode: gather every per-chunk accumulator to rank 0, indexed by chunk id.
template <class Acc>
std::vector<Acc> gather_by_chunk(const std::vector<Acc>& local, const ChunkPlan& plan, MPI_Comm comm, CommStats& cs) {
  constexpr int D = doubles_of<Acc>();
  std::vector<int> counts(static_cast<std::size_t>(plan.nranks)), displs(counts.size());
  int off = 0;
  for (int r = 0; r < plan.nranks; ++r) {
    counts[static_cast<std::size_t>(r)] = static_cast<int>(plan.local_count(r)) * D;
    displs[static_cast<std::size_t>(r)] = off;
    off += counts[static_cast<std::size_t>(r)];
  }
  std::vector<Acc> recv(plan.rank == 0 ? plan.n_chunks : 0);
  MPI_Gatherv(local.data(), static_cast<int>(local.size()) * D, MPI_DOUBLE, recv.data(), counts.data(),
              displs.data(), MPI_DOUBLE, 0, comm);
  cs.bytes_sent += static_cast<double>(local.size() * sizeof(Acc));
  if (plan.rank != 0) return {};
  std::vector<Acc> by_chunk(plan.n_chunks);
  for (int r = 0; r < plan.nranks; ++r) {
    const std::uint64_t base = static_cast<std::uint64_t>(displs[static_cast<std::size_t>(r)] / D);
    for (std::uint64_t j = 0; j < plan.local_count(r); ++j)
      by_chunk[static_cast<std::uint64_t>(r) + j * static_cast<std::uint64_t>(plan.nranks)] = recv[base + j];
  }
  return by_chunk;
}

/// Sequential left fold in chunk-id order: the fixed merge order that makes results bitwise
/// independent of (P, T).
template <class Acc>
Acc fold(const std::vector<Acc>& v, std::size_t count) {
  Acc r{};
  for (std::size_t i = 0; i < count && i < v.size(); ++i) r.merge_in(v[i]);
  return r;
}

template <class Acc>
std::vector<Acc> unpad(const std::vector<Padded<Acc>>& slots) {
  std::vector<Acc> out(slots.size());
  for (std::size_t i = 0; i < slots.size(); ++i) out[i] = slots[i].v;
  return out;
}

/// If rank 0 hit an error, propagate it to every rank so all throw together (no hangs).
void bcast_error(const std::optional<std::string>& err, MPI_Comm comm, int rank) {
  int len = (rank == 0 && err) ? static_cast<int>(err->size()) + 1 : 0;
  MPI_Bcast(&len, 1, MPI_INT, 0, comm);
  if (len == 0) return;
  std::string msg(static_cast<std::size_t>(len), '\0');
  if (rank == 0) std::memcpy(msg.data(), err->c_str(), static_cast<std::size_t>(len));
  MPI_Bcast(msg.data(), len, MPI_CHAR, 0, comm);
  throw std::runtime_error(msg.c_str());
}

/// Maximum of each timing phase across ranks (spec 7.2 timing rules).
std::vector<double> max_across(const std::vector<double>& v, MPI_Comm comm) {
  std::vector<double> out(v.size());
  MPI_Reduce(v.data(), out.data(), static_cast<int>(v.size()), MPI_DOUBLE, MPI_MAX, 0, comm);
  return out;
}

double sum_across(double v, MPI_Comm comm) {
  double out = 0;
  MPI_Reduce(&v, &out, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
  return out;
}

/// Thread-local generator factory. Philox: a fresh generator per chunk (state = path id).
/// mt19937 baseline: one engine per thread, seeded seed + rank*T + thread, persisting across chunks.
struct GenFactory {
  const SimCfg& sim;
  int rank, threads;
  std::vector<std::optional<MtNormalGen>> mt;
  GenFactory(const SimCfg& s, int r, int t) : sim(s), rank(r), threads(t), mt(static_cast<std::size_t>(t)) {
    if (sim.rng == RngKind::Mt19937)
      for (int i = 0; i < t; ++i)
        mt[static_cast<std::size_t>(i)].emplace(sim.seed + static_cast<std::uint64_t>(rank) * t + i, sim.normal);
  }
  template <class F>
  void with(int tid, F&& f) {
    if (sim.rng == RngKind::Mt19937) {
      f(*mt[static_cast<std::size_t>(tid)]);
    } else {
      PhiloxNormalGen g(sim.seed, sim.normal, /*stream=*/0);
      f(g);
    }
  }
};

/// Run body(tid, local_j, chunk_id, begin, end) over this rank's chunks with dynamic scheduling.
template <class Body>
void for_local_chunks(const ChunkPlan& plan, Body&& body) {
  const auto nlocal = static_cast<std::int64_t>(plan.local_count());
#pragma omp parallel for schedule(dynamic, 1)
  for (std::int64_t j = 0; j < nlocal; ++j) {
    const auto uj = static_cast<std::uint64_t>(j);
    const std::uint64_t k = plan.chunk_id(uj);
    body(omp_get_thread_num(), uj, k, plan.begin(k), plan.end(k));
  }
}

std::string mpi_library_version() {
  char buf[MPI_MAX_LIBRARY_VERSION_STRING];
  int len = 0;
  MPI_Get_library_version(buf, &len);
  std::string s(buf, static_cast<std::size_t>(len));
  const auto nl = s.find_first_of("\r\n,");
  return nl == std::string::npos ? s : s.substr(0, nl);
}

// ---------------------------------------------------------------------------------------------
// Pricing
// ---------------------------------------------------------------------------------------------

template <class Gen>
void price_chunk(const PayoffParams& p, bool anti, Gen& g, std::uint64_t b, std::uint64_t e, PriceAcc& acc,
                 std::vector<double>& z) {
  const int m = p.steps;
  const bool path_dependent = p.type != OptionType::European;
  for (std::uint64_t i = b; i < e; ++i) {
    g.begin_path(i);
    Eval a{}, c{};
    if (!path_dependent) {
      const double z0 = g.next_pair().first;
      a = eval_european(p, z0);
      if (anti) c = eval_european(p, -z0);
    } else {
      for (int j = 0; j < m; j += 2) {
        const auto pr = g.next_pair();
        z[static_cast<std::size_t>(j)] = pr.first;
        if (j + 1 < m) z[static_cast<std::size_t>(j) + 1] = pr.second;
      }
      a = eval_path(p, z.data(), m, 1.0);
      if (anti) c = eval_path(p, z.data(), m, -1.0);
    }
    if (anti) {
      acc.plain.push(a.y);
      acc.plain.push(c.y);
      acc.unit.push(0.5 * (a.x + c.x), 0.5 * (a.y + c.y));
    } else {
      acc.plain.push(a.y);
      acc.unit.push(a.x, a.y);
    }
  }
}

json reference_for(const Config& c, const PriceEstimate& est) {
  const auto& m = c.model;
  const auto& o = c.option;
  double ref = std::nan("");
  std::string method;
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
  if (std::isnan(ref)) return nullptr;
  json r = {{"method", method}, {"value", ref}, {"abs_error", std::fabs(est.estimate - ref)}};
  r["z_score"] = est.std_error > 0 ? (est.estimate - ref) / est.std_error : 0.0;
  return r;
}

json run_price(const Config& cfg, const RunContext& ctx) {
  MPI_Barrier(ctx.comm);
  const double t0 = MPI_Wtime();

  const SimCfg& sim = cfg.sim;
  const bool anti = sim.antithetic;
  const std::uint64_t n_units = anti ? sim.paths / 2 : sim.paths;
  const ChunkPlan plan(n_units, sim.chunk_size, ctx.rank, ctx.nranks);
  const PayoffParams pp = PayoffParams::from(cfg);
  std::vector<Padded<PriceAcc>> slots(plan.local_count());
  GenFactory gens(sim, ctx.rank, ctx.threads);
  const double t1 = MPI_Wtime();

#pragma omp parallel
  {
    std::vector<double> z(static_cast<std::size_t>(pp.steps) + 1);
    const int tid = omp_get_thread_num();
    const auto nlocal = static_cast<std::int64_t>(plan.local_count());
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t j = 0; j < nlocal; ++j) {
      const auto uj = static_cast<std::uint64_t>(j);
      const std::uint64_t k = plan.chunk_id(uj);
      gens.with(tid, [&](auto& g) { price_chunk(pp, anti, g, plan.begin(k), plan.end(k), slots[uj].v, z); });
    }
  }
  const double t2 = MPI_Wtime();

  CommStats cs;
  const std::vector<PriceAcc> local = unpad(slots);
  PriceAcc total{};
  std::vector<PriceAcc> by_chunk;
  if (sim.deterministic) {
    by_chunk = gather_by_chunk(local, plan, ctx.comm, cs);
    if (ctx.rank == 0) total = fold(by_chunk, by_chunk.size());
  } else {
    total = reduce_fast(local, ctx.comm, cs);
  }
  const double t3 = MPI_Wtime();

  const auto tmax = max_across({t3 - t0, t1 - t0, t2 - t1, t3 - t2}, ctx.comm);
  const double bytes = sum_across(cs.bytes_sent, ctx.comm);
  if (ctx.rank != 0) return json::object();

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

  json conv = json::array();
  if (sim.deterministic && cfg.convergence_points > 0 && !by_chunk.empty()) {
    // Running chunk-prefix accumulators: geometrically spaced checkpoints, no extra simulation.
    const std::size_t K = by_chunk.size();
    std::vector<std::size_t> marks;
    const int pts = cfg.convergence_points;
    for (int i = 0; i < pts; ++i) {
      const double f = pts == 1 ? 1.0 : static_cast<double>(i) / (pts - 1);
      auto kk = static_cast<std::size_t>(std::llround(std::pow(static_cast<double>(K), f)));
      kk = std::clamp<std::size_t>(kk, 1, K);
      if (marks.empty() || kk > marks.back()) marks.push_back(kk);
    }
    PriceAcc run{};
    std::size_t done = 0;
    for (std::size_t mk : marks) {
      for (; done < mk; ++done) run.merge_in(by_chunk[done]);
      const PriceEstimate e = finalize_price(run, sim.control_variate, pp.control_mean);
      conv.push_back({{"paths", run.plain.n}, {"estimate", e.estimate}, {"std_error", e.std_error}});
    }
  }
  out["convergence"] = conv;
  out["parallel"] = {{"ranks", ctx.nranks},
                     {"threads_per_rank", ctx.threads},
                     {"chunks", plan.n_chunks},
                     {"chunk_size", sim.chunk_size},
                     {"reduction", sim.deterministic ? "deterministic" : "fast"},
                     {"comm_bytes", bytes}};
  out["timing"] = {{"total_s", tmax[0]}, {"setup_s", tmax[1]}, {"simulate_s", tmax[2]}, {"reduce_s", tmax[3]}};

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

// ---------------------------------------------------------------------------------------------
// VaR / ES
// ---------------------------------------------------------------------------------------------

struct VarAcc {
  Welford w;
  double mn = std::numeric_limits<double>::infinity();
  double mx = -std::numeric_limits<double>::infinity();
  double tail_n = 0, tail_sum = 0;  // samples >= current tail threshold
  void merge_in(const VarAcc& o) noexcept {
    w = Welford::merge(w, o.w);
    mn = std::min(mn, o.mn);
    mx = std::max(mx, o.mx);
    tail_n += o.tail_n;
    tail_sum += o.tail_sum;
  }
};

struct LossModel {
  std::size_t m = 0;
  std::vector<double> chol, drift, vol, value0;  // value0[a] = w_a * S0_a
  double v0 = 0;
  explicit LossModel(const VarCfg& v) : m(v.assets.size()), chol(cholesky(v.correlation)) {
    for (std::size_t a = 0; a < m; ++a) {
      const auto& as = v.assets[a];
      drift.push_back((as.mu - 0.5 * as.sigma * as.sigma) * v.horizon);
      vol.push_back(as.sigma * std::sqrt(v.horizon));
      value0.push_back(v.weights[a] * as.s0);
      v0 += value0.back();
    }
  }
  /// Loss L = V0 - V_h for path i. eps must hold m+1 doubles. Normals: block b -> eps[2b], eps[2b+1].
  template <class Gen>
  double loss(Gen& g, std::uint64_t i, double* eps) const noexcept {
    g.begin_path(i);
    for (std::size_t b = 0; b < m; b += 2) {
      const auto pr = g.next_pair();
      eps[b] = pr.first;
      eps[b + 1] = pr.second;
    }
    double vh = 0;
    for (std::size_t a = 0; a < m; ++a) {
      double z = 0;
      for (std::size_t k = 0; k <= a; ++k) z += chol[a * m + k] * eps[k];
      vh += value0[a] * std::exp(drift[a] + vol[a] * z);
    }
    return v0 - vh;
  }
};

json run_var(const Config& cfg, const RunContext& ctx) {
  MPI_Barrier(ctx.comm);
  const double t0 = MPI_Wtime();
  const SimCfg& sim = cfg.sim;
  const VarCfg& vc = *cfg.var;
  const LossModel lm(vc);
  GenFactory gens(sim, ctx.rank, ctx.threads);
  CommStats cs;
  const int T = ctx.threads;
  const auto B = static_cast<std::size_t>(vc.bins);
  std::optional<std::string> err;

  // ---- Pass 1: pilot (always deterministic so the histogram range is identical for any (P,T)).
  const std::uint64_t n_pilot = std::min<std::uint64_t>(vc.pilot_paths, sim.paths);
  const ChunkPlan pilot_plan(n_pilot, sim.chunk_size, ctx.rank, ctx.nranks);
  std::vector<Padded<VarAcc>> pslots(pilot_plan.local_count());
  {
    std::vector<std::vector<double>> eps(static_cast<std::size_t>(T), std::vector<double>(lm.m + 2));
    for_local_chunks(pilot_plan, [&](int tid, std::uint64_t j, std::uint64_t, std::uint64_t b, std::uint64_t e) {
      gens.with(tid, [&](auto& g) {
        VarAcc& a = pslots[j].v;
        for (std::uint64_t i = b; i < e; ++i) {
          const double l = lm.loss(g, i, eps[static_cast<std::size_t>(tid)].data());
          a.w.push(l);
          a.mn = std::min(a.mn, l);
          a.mx = std::max(a.mx, l);
        }
      });
    });
  }
  const auto pilot_by_chunk = gather_by_chunk(unpad(pslots), pilot_plan, ctx.comm, cs);
  double range[2] = {0, 0};
  VarAcc pilot{};
  if (ctx.rank == 0) {
    pilot = fold(pilot_by_chunk, pilot_by_chunk.size());
    const double sd = std::sqrt(pilot.w.variance());
    double lo = pilot.w.mean - 8.0 * sd, hi = pilot.w.mean + 8.0 * sd;
    bool long_only = true;
    for (double w : vc.weights) long_only = long_only && w >= 0;
    if (long_only) hi = std::min(hi, lm.v0);  // loss can never exceed V0 for a long-only book
    if (!(hi > lo)) {                         // zero-volatility degenerate case
      const double eps = 1e-9 * (std::fabs(pilot.w.mean) + 1.0);
      lo = pilot.w.mean - eps;
      hi = pilot.w.mean + eps;
    }
    range[0] = lo;
    range[1] = hi;
  }
  MPI_Bcast(range, 2, MPI_DOUBLE, 0, ctx.comm);
  const HistSpec coarse{range[0], range[1], vc.bins};
  const double t1 = MPI_Wtime();

  // ---- Pass 2: main histogram pass (+ optional exact-reference loss capture).
  const ChunkPlan plan(sim.paths, sim.chunk_size, ctx.rank, ctx.nranks);
  std::vector<Padded<VarAcc>> slots(plan.local_count());
  std::vector<std::vector<std::uint64_t>> thist(static_cast<std::size_t>(T), std::vector<std::uint64_t>(B + 2, 0));
  std::vector<double> local_losses;
  if (vc.exact_reference) local_losses.resize(plan.local_count() * sim.chunk_size);
  {
    std::vector<std::vector<double>> eps(static_cast<std::size_t>(T), std::vector<double>(lm.m + 2));
    for_local_chunks(plan, [&](int tid, std::uint64_t j, std::uint64_t, std::uint64_t b, std::uint64_t e) {
      gens.with(tid, [&](auto& g) {
        auto& hist = thist[static_cast<std::size_t>(tid)];
        VarAcc& a = slots[j].v;
        for (std::uint64_t i = b; i < e; ++i) {
          const double l = lm.loss(g, i, eps[static_cast<std::size_t>(tid)].data());
          ++hist[coarse.index(l)];
          a.w.push(l);
          a.mn = std::min(a.mn, l);
          a.mx = std::max(a.mx, l);
          if (l >= coarse.hi) {
            a.tail_n += 1;
            a.tail_sum += l;
          }
          if (vc.exact_reference) local_losses[j * sim.chunk_size + (i - b)] = l;
        }
      });
    });
  }
  std::vector<std::uint64_t> lhist(B + 2, 0), ghist(ctx.rank == 0 ? B + 2 : 0, 0);
  for (const auto& h : thist)
    for (std::size_t i = 0; i < B + 2; ++i) lhist[i] += h[i];
  const double t2 = MPI_Wtime();
  MPI_Reduce(lhist.data(), ghist.data(), static_cast<int>(B + 2), MPI_UINT64_T, MPI_SUM, 0, ctx.comm);
  cs.bytes_sent += static_cast<double>((B + 2) * sizeof(std::uint64_t));
  VarAcc main_acc{};
  if (sim.deterministic) {
    const auto v = gather_by_chunk(unpad(slots), plan, ctx.comm, cs);
    if (ctx.rank == 0) main_acc = fold(v, v.size());
  } else {
    main_acc = reduce_fast(unpad(slots), ctx.comm, cs);
  }

  const double n = static_cast<double>(sim.paths);
  const double target = vc.confidence * n;
  QuantileLocation cq;
  double fine_range[2] = {0, 0};
  if (ctx.rank == 0) {
    try {
      cq = locate_quantile(coarse, ghist, target);
      fine_range[0] = coarse.bin_lo(cq.bin);
      fine_range[1] = fine_range[0] + coarse.width();
    } catch (const std::exception& ex) {
      err = ex.what();
    }
  }
  bcast_error(err, ctx.comm, ctx.rank);
  const double t3 = MPI_Wtime();

  // ---- Pass 3: refinement — re-simulate the same path ids and histogram only the quantile bin.
  json out;
  double var_est = 0, es_est = 0, quant_width = coarse.width();
  std::vector<std::uint64_t> gfine;
  VarAcc refine_acc{};
  HistSpec fine{};
  if (vc.refine) {
    MPI_Bcast(fine_range, 2, MPI_DOUBLE, 0, ctx.comm);
    fine = HistSpec{fine_range[0], fine_range[1], vc.bins};
    std::vector<Padded<VarAcc>> rslots(plan.local_count());
    std::vector<std::vector<std::uint64_t>> tf(static_cast<std::size_t>(T), std::vector<std::uint64_t>(B + 2, 0));
    std::vector<std::vector<double>> eps(static_cast<std::size_t>(T), std::vector<double>(lm.m + 2));
    for_local_chunks(plan, [&](int tid, std::uint64_t j, std::uint64_t, std::uint64_t b, std::uint64_t e) {
      gens.with(tid, [&](auto& g) {
        auto& hist = tf[static_cast<std::size_t>(tid)];
        VarAcc& a = rslots[j].v;
        for (std::uint64_t i = b; i < e; ++i) {
          const double l = lm.loss(g, i, eps[static_cast<std::size_t>(tid)].data());
          if (l >= fine.lo && l < fine.hi) ++hist[fine.index(l)];
          if (l >= fine.hi) {
            a.tail_n += 1;
            a.tail_sum += l;
          }
        }
      });
    });
    std::vector<std::uint64_t> lf(B + 2, 0);
    gfine.assign(ctx.rank == 0 ? B + 2 : 0, 0);
    for (const auto& h : tf)
      for (std::size_t i = 0; i < B + 2; ++i) lf[i] += h[i];
    MPI_Reduce(lf.data(), gfine.data(), static_cast<int>(B + 2), MPI_UINT64_T, MPI_SUM, 0, ctx.comm);
    cs.bytes_sent += static_cast<double>((B + 2) * sizeof(std::uint64_t));
    if (sim.deterministic) {
      const auto v = gather_by_chunk(unpad(rslots), plan, ctx.comm, cs);
      if (ctx.rank == 0) refine_acc = fold(v, v.size());
    } else {
      refine_acc = reduce_fast(unpad(rslots), ctx.comm, cs);
    }
    if (ctx.rank == 0) {
      try {
        const QuantileLocation fq = locate_quantile(fine, gfine, target, cq.below);
        var_est = fq.value;
        es_est = expected_shortfall(fine, gfine, fq, target, refine_acc.tail_n, refine_acc.tail_sum);
        quant_width = fine.width();
      } catch (const std::exception& ex) {
        err = std::string("refinement failed: ") + ex.what();
      }
    }
    bcast_error(err, ctx.comm, ctx.rank);
  } else if (ctx.rank == 0) {
    var_est = cq.value;
    es_est = expected_shortfall(coarse, ghist, cq, target, main_acc.tail_n, main_acc.tail_sum);
  }
  const double t4 = MPI_Wtime();

  // ---- Optional exact reference: gather every loss to rank 0 and sort (small N only).
  json exact = nullptr;
  if (vc.exact_reference) {
    std::vector<double> compact;
    compact.reserve(sim.paths / static_cast<std::uint64_t>(ctx.nranks) + sim.chunk_size);
    for (std::uint64_t j = 0; j < plan.local_count(); ++j) {
      const std::uint64_t k = plan.chunk_id(j);
      const std::uint64_t len = plan.end(k) - plan.begin(k);
      compact.insert(compact.end(), local_losses.begin() + static_cast<std::ptrdiff_t>(j * sim.chunk_size),
                     local_losses.begin() + static_cast<std::ptrdiff_t>(j * sim.chunk_size + len));
    }
    int cnt = static_cast<int>(compact.size());
    std::vector<int> counts(static_cast<std::size_t>(ctx.nranks)), displs(counts.size());
    MPI_Gather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, ctx.comm);
    int tot = 0;
    for (std::size_t r = 0; r < counts.size(); ++r) {
      displs[r] = tot;
      tot += counts[r];
    }
    std::vector<double> all(ctx.rank == 0 ? static_cast<std::size_t>(tot) : 0);
    MPI_Gatherv(compact.data(), cnt, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, ctx.comm);
    if (ctx.rank == 0) {
      std::sort(all.begin(), all.end());
      const auto idx = static_cast<std::size_t>(std::ceil(vc.confidence * static_cast<double>(all.size()))) - 1;
      double s = 0;
      for (std::size_t i = idx; i < all.size(); ++i) s += all[i];
      const double ev = all[idx];
      const double ee = s / static_cast<double>(all.size() - idx);
      exact = {{"var", ev},
               {"es", ee},
               {"abs_error_var", std::fabs(var_est - ev)},
               {"abs_error_es", std::fabs(es_est - ee)},
               {"error_in_bin_widths", std::fabs(var_est - ev) / quant_width}};
    }
  }
  const double t5 = MPI_Wtime();

  const auto tmax = max_across({t5 - t0, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4}, ctx.comm);
  const double bytes = sum_across(cs.bytes_sent, ctx.comm);
  if (ctx.rank != 0) return json::object();

  const double density = cq.in_bin / (n * coarse.width());
  const double half = quantile_ci_halfwidth(vc.confidence, n, density);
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
                       {"std", std::sqrt(main_acc.w.variance())},
                       {"min", main_acc.mn},
                       {"max", main_acc.mx},
                       {"pilot_paths", n_pilot}};
  if (vc.assets.size() == 1) {
    const auto& a = vc.assets[0];
    const AnalyticVar av = single_asset_var(vc.weights[0], a.s0, a.mu, a.sigma, vc.horizon, vc.confidence);
    out["reference"] = {{"method", "analytic_lognormal"},
                        {"var", av.var},
                        {"es", av.es},
                        {"abs_error_var", std::fabs(var_est - av.var)},
                        {"abs_error_es", std::fabs(es_est - av.es)},
                        {"within_ci", std::fabs(var_est - av.var) <= half}};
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
                     {"histogram_bytes_per_rank", static_cast<double>((B + 2) * sizeof(std::uint64_t))}};
  out["timing"] = {{"total_s", tmax[0]}, {"pilot_s", tmax[1]}, {"simulate_s", tmax[2]},
                   {"reduce_s", tmax[3]}, {"refine_s", tmax[4]}, {"exact_s", tmax[5]}};
  Sha256 h;
  h.update_double(var_est);
  h.update_double(es_est);
  h.update(ghist.data(), ghist.size() * sizeof(std::uint64_t));
  if (!gfine.empty()) h.update(gfine.data(), gfine.size() * sizeof(std::uint64_t));
  out["reproducibility"] = {{"seed", sim.seed},
                            {"rng", to_string(sim.rng)},
                            {"normal", to_string(sim.normal)},
                            {"deterministic", sim.deterministic},
                            {"result_hash", "sha256:" + h.hex()}};
  return out;
}

}  // namespace

PriceEstimate finalize_price(const PriceAcc& acc, bool control_variate, double control_mean) {
  PriceEstimate e;
  const BiWelford& u = acc.unit;
  e.var_plain = acc.plain.variance();
  if (u.n < 1) return e;
  if (control_variate) {
    e.beta = u.beta();
    e.rho2 = u.rho2();
    e.estimate = u.my - e.beta * (u.mx - control_mean);
    e.std_error = u.n > 1 ? std::sqrt(u.var_y() * (1.0 - e.rho2) / u.n) : 0.0;
  } else {
    e.estimate = u.my;
    e.std_error = u.n > 1 ? std::sqrt(u.var_y() / u.n) : 0.0;
  }
  const double plain_se2 = acc.plain.n > 0 ? e.var_plain / acc.plain.n : 0.0;
  e.vrf = e.std_error > 0 ? plain_se2 / (e.std_error * e.std_error) : 1.0;
  return e;
}

json environment_info(const RunContext& ctx) {
  json env;
  env["mpi"] = mpi_library_version();
  env["compiler"] = std::string("g++ ") + __VERSION__;
  env["flags"] = MCPAR_FLAGS;
  env["omp_max_threads"] = ctx.threads;
  const char* bind = std::getenv("OMP_PROC_BIND");
  const char* places = std::getenv("OMP_PLACES");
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
