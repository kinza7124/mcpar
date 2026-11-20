#pragma once
// Closed-form references used to validate the Monte Carlo engine.
#include <algorithm>
#include <cmath>

#include "mcpar/normal.hpp"

namespace mcpar {

enum class OptionStyle { Call, Put };

/// Black-Scholes price of a European option.
inline double bs_price(double s0, double k, double r, double sigma, double t, OptionStyle style) noexcept {
  const double df = std::exp(-r * t);
  if (sigma <= 0.0 || t <= 0.0) {
    const double fwd = s0 * std::exp(r * t);
    return df * (style == OptionStyle::Call ? std::max(fwd - k, 0.0) : std::max(k - fwd, 0.0));
  }
  if (k <= 0.0) return style == OptionStyle::Call ? s0 : 0.0;
  const double vs = sigma * std::sqrt(t);
  const double d1 = (std::log(s0 / k) + (r + 0.5 * sigma * sigma) * t) / vs;
  const double d2 = d1 - vs;
  if (style == OptionStyle::Call) return s0 * norm_cdf(d1) - k * df * norm_cdf(d2);
  return k * df * norm_cdf(-d2) - s0 * norm_cdf(-d1);
}

/// Geometric-average Asian option, discrete monitoring at t_i = i*T/m (i = 1..m), Kemna-Vorst style.
/// ln G ~ N(mu_g, var_g) with mu_g = ln S0 + (r - s^2/2) * T(m+1)/(2m),
/// var_g = s^2 * T (m+1)(2m+1) / (6 m^2).
inline double geometric_asian_price(double s0, double k, double r, double sigma, double t, int m,
                                    OptionStyle style) noexcept {
  const double dm = static_cast<double>(m);
  const double mu_g = std::log(s0) + (r - 0.5 * sigma * sigma) * t * (dm + 1.0) / (2.0 * dm);
  const double var_g = sigma * sigma * t * (dm + 1.0) * (2.0 * dm + 1.0) / (6.0 * dm * dm);
  const double df = std::exp(-r * t);
  const double eg = std::exp(mu_g + 0.5 * var_g);  // E[G]
  if (var_g <= 0.0) {
    const double g = std::exp(mu_g);
    return df * (style == OptionStyle::Call ? std::max(g - k, 0.0) : std::max(k - g, 0.0));
  }
  if (k <= 0.0) return style == OptionStyle::Call ? df * eg : 0.0;
  const double sg = std::sqrt(var_g);
  const double d1 = (mu_g - std::log(k) + var_g) / sg;
  const double d2 = d1 - sg;
  if (style == OptionStyle::Call) return df * (eg * norm_cdf(d1) - k * norm_cdf(d2));
  return df * (k * norm_cdf(-d2) - eg * norm_cdf(-d1));
}

/// E[G] discounted: expectation of the geometric-average control variate (used for the Asian CV).
inline double geometric_mean_expectation(double s0, double r, double sigma, double t, int m) noexcept {
  const double dm = static_cast<double>(m);
  const double mu_g = std::log(s0) + (r - 0.5 * sigma * sigma) * t * (dm + 1.0) / (2.0 * dm);
  const double var_g = sigma * sigma * t * (dm + 1.0) * (2.0 * dm + 1.0) / (6.0 * dm * dm);
  return std::exp(-r * t) * std::exp(mu_g + 0.5 * var_g);
}

/// Continuously monitored down-and-out call, barrier B <= K (Merton / Reiner-Rubinstein).
/// Returns NaN if B > K (formula not implemented for that case).
inline double down_and_out_call_continuous(double s0, double k, double b, double r, double sigma,
                                           double t) noexcept {
  if (b > k) return std::nan("");
  if (s0 <= b) return 0.0;
  const double vs = sigma * std::sqrt(t);
  const double lam = (r + 0.5 * sigma * sigma) / (sigma * sigma);
  const double y = std::log(b * b / (s0 * k)) / vs + lam * vs;
  const double cdi = s0 * std::pow(b / s0, 2.0 * lam) * norm_cdf(y) -
                     k * std::exp(-r * t) * std::pow(b / s0, 2.0 * lam - 2.0) * norm_cdf(y - vs);
  return bs_price(s0, k, r, sigma, t, OptionStyle::Call) - cdi;
}

/// Broadie-Glasserman-Kou (1997) continuity correction: a discretely monitored barrier B with m
/// monitoring dates ~ a continuous barrier B * exp(-beta * sigma * sqrt(T/m)), beta = -zeta(1/2)/sqrt(2pi).
inline double bgk_shifted_barrier_down(double b, double sigma, double t, int m) noexcept {
  constexpr double beta = 0.5825971579390106;
  return b * std::exp(-beta * sigma * std::sqrt(t / m));
}

}  // namespace mcpar
