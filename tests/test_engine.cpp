// M2/M4/M5 in-process engine tests (single MPI rank, varying OpenMP threads) + config validation.
#include <omp.h>

#include <cmath>
#include <string>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "mcpar/config.hpp"
#include "mcpar/engine.hpp"
#include "mcpar/payoffs.hpp"

using namespace mcpar;
using Catch::Approx;

namespace {

json price_cfg(std::uint64_t paths, std::uint64_t seed, json vr = json::array(), bool det = true) {
  return {{"task", "price"},
          {"model", {{"s0", 100.0}, {"r", 0.05}, {"sigma", 0.2}, {"T", 1.0}}},
          {"option", {{"type", "european"}, {"style", "call"}, {"strike", 100.0}}},
          {"sim", {{"paths", paths}, {"seed", seed}, {"chunk_size", 4096}, {"variance_reduction", vr},
                   {"deterministic", det}}},
          {"output", {{"convergence_points", 5}}}};
}

json run(const json& j, int threads) {
  omp_set_num_threads(threads);
  RunContext ctx;
  ctx.threads = threads;
  return run_task(parse_config(j), ctx);
}

bool rejects(const json& j) {
  try {
    (void)parse_config(j);
  } catch (const ConfigError&) {
    return true;
  }
  return false;
}

}  // namespace

TEST_CASE("European price within 4 std errors of Black-Scholes; CI coverage over 20 seeds", "[engine][statistical]") {
  for (const json& vr : {json::array(), json{"antithetic"}, json{"control_variate"}, json{"antithetic", "control_variate"}}) {
    int covered = 0;
    for (int seed = 1; seed <= 20; ++seed) {
      const json r = run(price_cfg(400'000, static_cast<std::uint64_t>(seed), vr), 4);
      const double z = r["reference"]["z_score"];
      INFO("vr=" << vr.dump() << " seed=" << seed << " z=" << z);
      CHECK(std::fabs(z) < 4.0);
      covered += std::fabs(z) < 1.959963984540054;
    }
    INFO("vr=" << vr.dump() << " coverage=" << covered << "/20");
    // Binomial(20, 0.95): P(X <= 16) ~ 1.6%. Spec range [90%, 99%] is applied over many more seeds in
    // the bench harness (RQ2, 30+ seeds); here we require >= 17/20 as a smoke check.
    CHECK(covered >= 17);
  }
}

TEST_CASE("Deterministic mode: 1 thread vs 8 threads bitwise identical", "[engine][repro]") {
  const json c = price_cfg(1'000'003, 99, json{"antithetic", "control_variate"});
  const json a = run(c, 1), b = run(c, 8);
  CHECK(a["reproducibility"]["result_hash"] == b["reproducibility"]["result_hash"]);
  CHECK(a["estimate"].get<double>() == b["estimate"].get<double>());
  CHECK(a["convergence"] == b["convergence"]);
}

TEST_CASE("Antithetic counts pair averages as units", "[engine]") {
  const json r = run(price_cfg(1'000'000, 5, json{"antithetic"}), 2);
  CHECK(r["units"].get<double>() == 500'000);
  CHECK(r["paths_used"].get<double>() == 1'000'000);
}

TEST_CASE("Asian: geometric matches closed form; arithmetic CV has VRF > 1", "[engine][asian]") {
  json g = price_cfg(1'000'000, 17);
  g["option"] = {{"type", "asian"}, {"style", "call"}, {"strike", 100.0}, {"steps", 12}, {"average", "geometric"}};
  const json rg = run(g, 4);
  CHECK(std::fabs(rg["reference"]["z_score"].get<double>()) < 4.0);
  CHECK(rg["reference"]["method"] == "geometric_asian_closed_form");

  json a = price_cfg(500'000, 18, json{"control_variate"});
  a["option"] = {{"type", "asian"}, {"style", "put"}, {"strike", 105.0}, {"steps", 24}};
  const json ra = run(a, 4);
  CHECK(ra["variance_reduction"]["vrf"].get<double>() > 1.0);
}

TEST_CASE("Barrier down-and-out call near BGK-corrected continuous price", "[engine][barrier]") {
  json b = price_cfg(400'000, 23);
  b["option"] = {{"type", "barrier"}, {"style", "call"}, {"strike", 100.0}, {"steps", 50}, {"barrier", 90.0}};
  const json r = run(b, 4);
  // BGK is an approximation; allow 4 std errors + 0.5% of price for residual discretisation bias.
  CHECK(r["reference"]["abs_error"].get<double>() < 4 * r["std_error"].get<double>() + 0.005 * r["estimate"].get<double>());
}

TEST_CASE("Payoff edge cases", "[payoffs]") {
  json c = price_cfg(10, 1);
  SECTION("K = 0 call equals S0") {
    c["option"]["strike"] = 0.0;
    c["sim"]["paths"] = 200'000;
    c["sim"]["variance_reduction"] = json{"control_variate"};
    const json r = run(c, 2);
    CHECK(r["estimate"].get<double>() == Approx(100.0).margin(1e-9));  // payoff == control exactly
  }
  SECTION("deep OTM call is ~0") {
    c["option"]["strike"] = 10'000.0;
    c["sim"]["paths"] = 100'000;
    CHECK(run(c, 2)["estimate"].get<double>() == 0.0);
  }
  SECTION("sigma -> 0 gives the discounted forward payoff") {
    c["model"]["sigma"] = 0.0;
    c["sim"]["paths"] = 1000;
    const double expect = std::max(100.0 * std::exp(0.05) - 100.0, 0.0) * std::exp(-0.05);
    const json r = run(c, 2);
    CHECK(r["estimate"].get<double>() == Approx(expect).epsilon(1e-12));
    CHECK(r["std_error"].get<double>() == Approx(0).margin(1e-12));
  }
  SECTION("PayoffParams vanilla") {
    CHECK(vanilla(110, 100, OptionStyle::Call) == 10);
    CHECK(vanilla(110, 100, OptionStyle::Put) == 0);
  }
}

TEST_CASE("VaR single asset: analytic within CI, histogram vs exact < 1 refined bin, thread-invariant", "[engine][var]") {
  const json v = {{"task", "var"},
                  {"sim", {{"paths", 1'000'000}, {"seed", 11}, {"deterministic", true}, {"chunk_size", 8192}}},
                  {"var",
                   {{"assets", {{{"s0", 100.0}, {"mu", 0.07}, {"sigma", 0.25}}}},
                    {"weights", {1000.0}},
                    {"horizon", 0.0396825},
                    {"confidence", 0.99},
                    {"exact_reference", true}}}};
  const json a = run(v, 1), b = run(v, 6);
  CHECK(a["reference"]["within_ci"].get<bool>());
  CHECK(a["exact"]["error_in_bin_widths"].get<double>() < 1.0);
  CHECK(a["reproducibility"]["result_hash"] == b["reproducibility"]["result_hash"]);
  CHECK(a["es"].get<double>() > a["var"].get<double>());
}

TEST_CASE("Config validation rejects bad input", "[config]") {
  const json ok = price_cfg(1000, 1);
  CHECK_FALSE(rejects(ok));
  auto with = [&](auto f) {
    json j = ok;
    f(j);
    return rejects(j);
  };
  CHECK(with([](json& j) { j["model"]["sigma"] = -0.2; }));
  CHECK(with([](json& j) { j["sim"]["paths"] = 0; }));
  CHECK(with([](json& j) { j["sim"]["chunk_size"] = 0; }));
  CHECK(with([](json& j) { j["sim"]["paths"] = -5; }));
  CHECK(with([](json& j) { j["sim"]["rng"] = "xorshift"; }));
  CHECK(with([](json& j) { j["sim"]["variance_reduction"] = json{"importance"}; }));
  CHECK(with([](json& j) { j["option"]["barrier"] = 90.0; }));      // european + barrier: incompatible
  CHECK(with([](json& j) { j["option"]["type"] = "barrier"; }));    // barrier without level
  CHECK(with([](json& j) { j["option"]["steps"] = 12; }));          // european with steps
  CHECK(with([](json& j) { j["model"]["T"] = 0.0; }));
  CHECK(with([](json& j) { j["bogus"] = 1; }));
  CHECK(with([](json& j) { j["model"]["s0"] = "100"; }));
  CHECK(with([](json& j) { j.erase("model"); }));
  CHECK(with([](json& j) {
    j = {{"task", "var"}, {"sim", {{"paths", 1000}}},
         {"var", {{"assets", {{{"s0", 1.0}, {"sigma", 0.1}}, {{"s0", 1.0}, {"sigma", 0.1}}}},
                  {"weights", {1.0, 1.0}}, {"correlation", {{1.0, 1.0}, {1.0, 1.0}}}}}};  // not PD
  }));
  CHECK(with([](json& j) {
    j = {{"task", "var"}, {"sim", {{"paths", 1000}, {"rng", "mt19937"}}},
         {"var", {{"assets", {{{"s0", 1.0}, {"sigma", 0.1}}}}, {"weights", {1.0}}}}};  // refine needs philox
  }));
}
