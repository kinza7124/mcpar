#pragma once
// Histogram-based quantile (VaR) and Expected Shortfall without a global sort (spec 6.7).
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "mcpar/normal.hpp"

using namespace std;

namespace mcpar {

/// Fixed-width histogram over [lo, hi) with `bins` interior bins plus underflow (index 0) and
/// overflow (index bins+1). Counts are integers, so summing them is exact and order-independent.
struct HistSpec {
  double lo = 0.0, hi = 1.0;
  int bins = 1;
  double width() const { return (hi - lo) / bins; }
  /// Index into a (bins+2)-sized count array.
  size_t index(double x) const {
    if (!(x >= lo)) return 0;          // below the range (also catches NaN) -> underflow bin
    if (x >= hi) return bins + 1;      // above the range -> overflow bin
    size_t b = (x - lo) / width();     // 0 .. bins-1
    if (b >= size_t(bins)) b = bins - 1;  // guard against rounding at the top edge
    return b + 1;
  }
  double bin_lo(int b) const { return lo + b * width(); }  // b = interior index 0..bins-1
};

struct QuantileLocation {
  int bin = -1;                  // interior bin index containing the quantile
  double below = 0.0;            // count strictly below that bin (incl. underflow)
  double in_bin = 0.0;           // count in that bin
  double value = 0.0;            // linearly interpolated quantile
};

/// Locate the alpha-quantile in a histogram (counts has bins+2 entries). `offset` is a count of
/// samples known to lie below counts[0] (used by the refinement pass). target = alpha * n_total.
inline QuantileLocation locate_quantile(const HistSpec& h, span<const uint64_t> counts, double target,
                                        double offset = 0.0) {
  // Walk the bins from the bottom, adding up counts, until the running total reaches target.
  double cum = offset + counts[0];
  if (cum >= target) throw runtime_error("VaR quantile lies in the histogram underflow bin; increase var.pilot_paths");
  for (int b = 0; b < h.bins; ++b) {
    const double c = counts[b + 1];
    if (cum + c >= target && c > 0) {
      QuantileLocation q;
      q.bin = b;
      q.below = cum;
      q.in_bin = c;
      q.value = h.bin_lo(b) + h.width() * ((target - cum) / c);
      return q;
    }
    cum += c;
  }
  throw runtime_error("VaR quantile lies in the histogram overflow bin; increase var.pilot_paths");
}

/// Expected Shortfall E[L | L >= q] from a histogram: partial quantile bin (mass above q placed at
/// the midpoint of [q, bin_hi]), full bins above at their midpoints, plus an exact tail (n, sum)
/// for everything above the histogram's upper edge.
inline double expected_shortfall(const HistSpec& h, span<const uint64_t> counts, const QuantileLocation& q,
                                 double target, double tail_n, double tail_sum) {
  const double bin_hi = h.bin_lo(q.bin) + h.width();
  const double part = q.below + q.in_bin - target;  // samples in the quantile bin above q
  double n = part + tail_n;
  double s = part * 0.5 * (q.value + bin_hi) + tail_sum;
  for (int b = q.bin + 1; b < h.bins; ++b) {
    const double c = counts[b + 1];
    n += c;
    s += c * (h.bin_lo(b) + 0.5 * h.width());
  }
  return n > 0 ? s / n : q.value;
}

/// Order-statistic normal-approximation CI half-width for the alpha-quantile:
/// z * sqrt(alpha (1-alpha) / n) / f(q), with density f estimated from the histogram bin.
inline double quantile_ci_halfwidth(double alpha, double n, double density, double z = 1.959963984540054) {
  if (density <= 0) return numeric_limits<double>::infinity();
  return z * sqrt(alpha * (1.0 - alpha) / n) / density;
}

/// Analytical VaR / ES for a single-asset GBM holding of `units` shares over horizon h.
struct AnalyticVar {
  double var, es;
};
inline AnalyticVar single_asset_var(double units, double s0, double mu, double sigma, double h, double alpha) {
  const double v0 = units * s0;
  const double zq = inv_norm_cdf(1.0 - alpha);
  const double vs = sigma * sqrt(h);
  const double var = v0 - v0 * exp((mu - 0.5 * sigma * sigma) * h + vs * zq);
  // E[V_h | Z <= zq] = v0 e^{mu h} Phi(zq - vs) / (1 - alpha)
  const double es = v0 - v0 * exp(mu * h) * norm_cdf(zq - vs) / (1.0 - alpha);
  return {var, es};
}

}  // namespace mcpar
