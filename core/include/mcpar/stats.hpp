#pragma once
// Streaming moment accumulators with the Chan et al. (1979) parallel merge.
#include <cmath>
#include <cstdint>

using namespace std;

namespace mcpar {

struct Welford {
  double n = 0.0;  // stored as double so the struct is a flat array of doubles (exact to 2^53)
  double mean = 0.0;
  double m2 = 0.0;

  void push(double x) {
    n += 1.0;
    const double d = x - mean;
    mean += d / n;
    m2 += d * (x - mean);
  }
  static Welford merge(const Welford& a, const Welford& b) {
    if (a.n == 0.0) return b;
    if (b.n == 0.0) return a;
    Welford r;
    r.n = a.n + b.n;
    const double d = b.mean - a.mean;
    r.mean = a.mean + d * (b.n / r.n);
    r.m2 = a.m2 + b.m2 + d * d * (a.n * b.n / r.n);
    return r;
  }
  double variance() const { return n > 1.0 ? m2 / (n - 1.0) : 0.0; }
  double std_error() const { return n > 1.0 ? sqrt(m2 / (n - 1.0) / n) : 0.0; }
};

/// Bivariate accumulator (Y = payoff, X = control) for control variates.
struct BiWelford {
  double n = 0.0;
  double mx = 0.0, my = 0.0;
  double m2x = 0.0, m2y = 0.0, cxy = 0.0;

  void push(double x, double y) {
    n += 1.0;
    const double dx = x - mx;
    const double dy = y - my;
    mx += dx / n;
    my += dy / n;
    m2x += dx * (x - mx);
    m2y += dy * (y - my);
    cxy += dx * (y - my);
  }
  static BiWelford merge(const BiWelford& a, const BiWelford& b) {
    if (a.n == 0.0) return b;
    if (b.n == 0.0) return a;
    BiWelford r;
    r.n = a.n + b.n;
    const double f = a.n * b.n / r.n;
    const double dx = b.mx - a.mx;
    const double dy = b.my - a.my;
    r.mx = a.mx + dx * (b.n / r.n);
    r.my = a.my + dy * (b.n / r.n);
    r.m2x = a.m2x + b.m2x + dx * dx * f;
    r.m2y = a.m2y + b.m2y + dy * dy * f;
    r.cxy = a.cxy + b.cxy + dx * dy * f;
    return r;
  }
  double var_y() const { return n > 1.0 ? m2y / (n - 1.0) : 0.0; }
  double beta() const { return m2x > 0.0 ? cxy / m2x : 0.0; }
  double rho2() const { return (m2x > 0.0 && m2y > 0.0) ? (cxy * cxy) / (m2x * m2y) : 0.0; }
};

/// Everything one chunk (or a merged set of chunks) knows about a pricing run.
/// Flat array of doubles: the MPI reduction / gather sends it as kAccDoubles contiguous doubles.
struct PriceAcc {
  BiWelford unit;   // i.i.d. units: Y = payoff unit (pair average if antithetic), X = control unit
  Welford plain;    // every individual discounted payoff evaluation (for the VRF baseline)

  void merge_in(const PriceAcc& o) {
    unit = BiWelford::merge(unit, o.unit);
    plain = Welford::merge(plain, o.plain);
  }
};
inline constexpr int kAccDoubles = 9;
static_assert(sizeof(PriceAcc) == kAccDoubles * sizeof(double));

}  // namespace mcpar
