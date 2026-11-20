// mcserial: a deliberately plain serial European call pricer (no chunks, no OpenMP, no MPI).
// Used only as the sanity baseline for speedup (spec section 9).
//   mcserial <paths> [seed] [s0 K r sigma T]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "mcpar/blackscholes.hpp"
#include "mcpar/rng_philox.hpp"
#include "mcpar/stats.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: mcserial <paths> [seed] [s0 K r sigma T]\n");
    return 2;
  }
  const auto n = std::strtoull(argv[1], nullptr, 10);
  const auto seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 42ull;
  const double s0 = argc > 3 ? std::atof(argv[3]) : 100, k = argc > 4 ? std::atof(argv[4]) : 100,
               r = argc > 5 ? std::atof(argv[5]) : 0.05, sigma = argc > 6 ? std::atof(argv[6]) : 0.2,
               t = argc > 7 ? std::atof(argv[7]) : 1.0;
  const auto t0 = std::chrono::steady_clock::now();
  mcpar::PhiloxNormalGen g(seed, mcpar::NormalMethod::BoxMuller);
  const double drift = (r - 0.5 * sigma * sigma) * t, vol = sigma * std::sqrt(t), df = std::exp(-r * t);
  mcpar::Welford w;
  for (unsigned long long i = 0; i < n; ++i) {
    g.begin_path(i);
    const double z = g.next_pair().first;
    const double st = s0 * std::exp(drift + vol * z);
    w.push(df * (st > k ? st - k : 0.0));
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("{\"estimate\": %.10f, \"std_error\": %.10g, \"paths\": %llu, \"wall_s\": %.6f, \"bs\": %.10f}\n", w.mean,
              w.std_error(), n, secs, mcpar::bs_price(s0, k, r, sigma, t, mcpar::OptionStyle::Call));
  return 0;
}
