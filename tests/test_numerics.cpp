// M1: Philox KATs, normal transforms, accumulators, closed forms.
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "mcpar/blackscholes.hpp"
#include "mcpar/normal.hpp"
#include "mcpar/rng_philox.hpp"
#include "mcpar/sha256.hpp"
#include "mcpar/stats.hpp"
#include "mcpar/var.hpp"

using namespace mcpar;
using Catch::Approx;

TEST_CASE("Philox4x32-10 matches Random123 known-answer vectors", "[philox]") {
  // Source: DEShawResearch/random123 tests/kat_vectors (lines "philox4x32 10 ...").
  struct Kat {
    Philox4x32Ctr ctr;
    Philox4x32Key key;
    Philox4x32Ctr out;
  };
  const Kat kats[] = {
      {{0, 0, 0, 0}, {0, 0}, {0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}},
      {{0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff},
       {0xffffffff, 0xffffffff},
       {0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd}},
      {{0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344},
       {0xa4093822, 0x299f31d0},
       {0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1}},
  };
  for (const auto& k : kats) CHECK(philox4x32<10>(k.ctr, k.key) == k.out);
}

TEST_CASE("u01_open never returns 0 or 1", "[philox]") {
  CHECK(u01_open(0, 0) > 0.0);
  CHECK(u01_open(0xffffffff, 0xffffffff) < 1.0);
  CHECK(u01_open(0x80000000, 0) == Approx(0.5).margin(1e-15));
}

TEST_CASE("Philox path stream depends only on (seed, path id)", "[philox]") {
  PhiloxNormalGen a(42, NormalMethod::BoxMuller), b(42, NormalMethod::BoxMuller);
  a.begin_path(123456789);
  (void)b.next_pair();  // b has other state first
  b.begin_path(123456789);
  for (int i = 0; i < 5; ++i) CHECK(a.next_pair() == b.next_pair());
  PhiloxNormalGen c(43, NormalMethod::BoxMuller);
  a.begin_path(7);
  c.begin_path(7);
  CHECK(a.next_pair() != c.next_pair());
}

TEST_CASE("inverse normal CDF (AS241) matches scipy.stats.norm.ppf", "[normal]") {
  const std::pair<double, double> ref[] = {  // tests/gen_scipy_refs.py
      {1e-12, -7.0344838253011313},  {1e-06, -4.7534243088228987},  {0.001, -3.0902323061678132},
      {0.01, -2.3263478740408408},   {0.025, -1.9599639845400545},  {0.3, -0.52440051270804089},
      {0.5, 0},                      {0.7, 0.52440051270804067},    {0.975, 1.959963984540054},
      {0.99, 2.3263478740408408},    {0.999999, 4.7534243088170873}};
  for (auto [p, x] : ref) CHECK(inv_norm_cdf(p) == Approx(x).epsilon(1e-13).margin(1e-14));
  for (double x : {-6.0, -2.0, -0.1, 0.0, 1.5, 5.0}) CHECK(inv_norm_cdf(norm_cdf(x)) == Approx(x).margin(1e-9));
}

TEST_CASE("Box-Muller over Philox: mean, variance and KS test at N=1e7", "[normal][statistical]") {
  const std::size_t n = 10'000'000;
  std::vector<double> z;
  z.reserve(n);
  PhiloxNormalGen g(2024, NormalMethod::BoxMuller);
  for (std::size_t i = 0; z.size() < n; ++i) {
    g.begin_path(i);
    const auto pr = g.next_pair();
    z.push_back(pr.first);
    z.push_back(pr.second);
  }
  Welford w;
  for (double v : z) w.push(v);
  CHECK(std::fabs(w.mean) < 5.0 / std::sqrt(static_cast<double>(n)));  // 5 sigma
  CHECK(std::fabs(w.variance() - 1.0) < 5.0 * std::sqrt(2.0 / static_cast<double>(n)));
  std::sort(z.begin(), z.end());
  double d = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double f = norm_cdf(z[i]);
    d = std::max({d, f - static_cast<double>(i) / n, static_cast<double>(i + 1) / n - f});
  }
  // KS critical value at alpha = 0.001: 1.949 / sqrt(n)
  CHECK(d * std::sqrt(static_cast<double>(n)) < 1.949);
}

TEST_CASE("Welford/BiWelford merge equals single pass", "[stats]") {
  std::mt19937_64 eng(1);
  std::normal_distribution<double> nd(3.0, 2.0);
  std::vector<double> x(100'001), y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = nd(eng);
    y[i] = 0.7 * x[i] + nd(eng);
  }
  Welford all;
  BiWelford ball;
  for (std::size_t i = 0; i < x.size(); ++i) {
    all.push(x[i]);
    ball.push(x[i], y[i]);
  }
  for (std::size_t parts : {2u, 7u, 1000u}) {
    Welford m;
    BiWelford bm;
    const std::size_t step = x.size() / parts + 1;
    for (std::size_t s = 0; s < x.size(); s += step) {
      Welford p;
      BiWelford bp;
      for (std::size_t i = s; i < std::min(x.size(), s + step); ++i) {
        p.push(x[i]);
        bp.push(x[i], y[i]);
      }
      m = Welford::merge(m, p);
      bm = BiWelford::merge(bm, bp);
    }
    CHECK(m.n == all.n);
    CHECK(m.mean == Approx(all.mean).epsilon(1e-12));
    CHECK(m.m2 == Approx(all.m2).epsilon(1e-12));
    CHECK(bm.cxy == Approx(ball.cxy).epsilon(1e-12));
    CHECK(bm.m2y == Approx(ball.m2y).epsilon(1e-12));
    CHECK(bm.my == Approx(ball.my).epsilon(1e-12));
  }
  CHECK(Welford::merge(Welford{}, all).mean == all.mean);
}

TEST_CASE("Black-Scholes matches reference values and scipy", "[closed_form]") {
  CHECK(bs_price(100, 100, 0.05, 0.2, 1, OptionStyle::Call) == Approx(10.4506).margin(1e-4));
  CHECK(bs_price(100, 100, 0.05, 0.2, 1, OptionStyle::Put) == Approx(5.5735).margin(1e-4));
  struct R {
    double s, k, r, sig, t;
    bool call;
    double v;
  };
  const R ref[] = {  // tests/gen_scipy_refs.py (scipy.stats.norm)
      {100.0, 100.0, 0.05, 0.2, 1.0, true, 10.450583572185565},  {100.0, 100.0, 0.05, 0.2, 1.0, false, 5.5735260222569707},
      {100.0, 90.0, 0.03, 0.3, 0.5, true, 14.880707205664976},   {100.0, 90.0, 0.03, 0.3, 0.5, false, 3.5407817699406081},
      {50.0, 60.0, 0.01, 0.45, 2.0, true, 9.6009918580600342},   {50.0, 60.0, 0.01, 0.45, 2.0, false, 18.412912256465344},
      {120.0, 100.0, 0.0, 0.15, 0.25, true, 20.020340154167087}, {120.0, 100.0, 0.0, 0.15, 0.25, false, 0.02034015416707835},
  };
  for (const auto& c : ref)
    CHECK(std::fabs(bs_price(c.s, c.k, c.r, c.sig, c.t, c.call ? OptionStyle::Call : OptionStyle::Put) - c.v) < 1e-9);
  // put-call parity
  const double c = bs_price(95, 100, 0.04, 0.25, 0.7, OptionStyle::Call);
  const double p = bs_price(95, 100, 0.04, 0.25, 0.7, OptionStyle::Put);
  CHECK(c - p == Approx(95 - 100 * std::exp(-0.04 * 0.7)).margin(1e-12));
}

TEST_CASE("Geometric Asian closed form matches scipy numerical integration", "[closed_form]") {
  CHECK(std::fabs(geometric_asian_price(100, 100, 0.05, 0.2, 1, 12, OptionStyle::Call) - 5.9402002216335408) < 1e-9);
  CHECK(std::fabs(geometric_asian_price(100, 95, 0.03, 0.35, 0.5, 50, OptionStyle::Call) - 8.5260025551289171) < 1e-9);
  // m = 1 collapses to Black-Scholes
  CHECK(geometric_asian_price(100, 100, 0.05, 0.2, 1, 1, OptionStyle::Call) ==
        Approx(bs_price(100, 100, 0.05, 0.2, 1, OptionStyle::Call)).epsilon(1e-12));
}

TEST_CASE("Barrier closed form sanity", "[closed_form]") {
  const double c = bs_price(100, 100, 0.05, 0.2, 1, OptionStyle::Call);
  const double doc = down_and_out_call_continuous(100, 100, 90, 0.05, 0.2, 1);
  CHECK(doc < c);
  CHECK(doc > 0);
  CHECK(down_and_out_call_continuous(100, 100, 1e-6, 0.05, 0.2, 1) == Approx(c).epsilon(1e-9));  // far barrier
  CHECK(down_and_out_call_continuous(100, 100, 100, 0.05, 0.2, 1) == Approx(0).margin(1e-12));   // knocked out
  CHECK(bgk_shifted_barrier_down(90, 0.2, 1, 252) < 90);
}

TEST_CASE("Single-asset analytic VaR matches scipy lognormal quantile", "[closed_form][var]") {
  CHECK(std::fabs(single_asset_var(1000, 100, 0.07, 0.25, 0.0396825, 0.99).var - 10802.497213475581) < 1e-7);
  CHECK(std::fabs(single_asset_var(10, 50, 0.0, 0.4, 1.0 / 252.0, 0.95).var - 20.451890232961659) < 1e-9);
}

TEST_CASE("Histogram quantile and ES on a known distribution", "[var]") {
  // Uniform losses on [0, 1000): quantile 0.95 = 950, ES = 975.
  HistSpec h{0, 1000, 100};
  std::vector<std::uint64_t> counts(102, 0);
  for (int i = 0; i < 1000000; ++i) ++counts[h.index((i + 0.5) / 1000.0)];
  const double target = 0.95 * 1e6;
  const auto q = locate_quantile(h, counts, target);
  CHECK(q.value == Approx(950).margin(h.width()));
  CHECK(expected_shortfall(h, counts, q, target, 0, 0) == Approx(975).margin(h.width()));
  CHECK(h.index(-1) == 0);
  CHECK(h.index(1000) == 101);
  CHECK(h.index(std::nan("")) == 0);
}

TEST_CASE("SHA-256 test vectors", "[util]") {
  Sha256 a;
  CHECK(a.hex() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  Sha256 b;
  b.update("abc", 3);
  CHECK(b.hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  Sha256 c;
  const std::string s = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  c.update(s.data(), s.size());
  CHECK(c.hex() == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}
