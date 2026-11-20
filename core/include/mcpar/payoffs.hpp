#pragma once
// Per-unit pricing kernels. A "unit" is one i.i.d. sample: a single path, or an antithetic pair
// (Z, -Z) whose payoff is the pair average (spec 6.4). Each unit produces
//   y  = discounted payoff unit, x = discounted control unit, and the individual payoffs for the
//   plain (no-variance-reduction) accumulator.
#include <algorithm>
#include <cmath>

#include "mcpar/blackscholes.hpp"
#include "mcpar/config.hpp"
#include "mcpar/models.hpp"

namespace mcpar {

struct PayoffParams {
  OptionType type;
  OptionStyle style;
  AsianAverage average;
  double s0, k, df, barrier;
  int steps;
  GbmStep terminal;  // one step of length T
  GbmStep step;      // one step of length T/steps
  double control_mean;  // E[X] for the control variate

  static PayoffParams from(const Config& c) {
    PayoffParams p{};
    p.type = c.option.type;
    p.style = c.option.style;
    p.average = c.option.average;
    p.s0 = c.model.s0;
    p.k = c.option.strike;
    p.df = std::exp(-c.model.r * c.model.T);
    p.barrier = c.option.barrier.value_or(0.0);
    p.steps = c.option.steps;
    p.terminal = GbmStep(c.model.r, c.model.sigma, c.model.T);
    p.step = GbmStep(c.model.r, c.model.sigma, c.model.T / c.option.steps);
    if (p.type == OptionType::Asian && p.average == AsianAverage::Arithmetic)
      p.control_mean = geometric_asian_price(c.model.s0, p.k, c.model.r, c.model.sigma, c.model.T, p.steps, p.style);
    else
      p.control_mean = c.model.s0;  // X = e^{-rT} S_T, a martingale
    return p;
  }
};

inline double vanilla(double s, double k, OptionStyle st) noexcept {
  return st == OptionStyle::Call ? std::max(s - k, 0.0) : std::max(k - s, 0.0);
}

struct Eval {
  double y, x;
};

/// European payoff from one normal z (sign already applied for antithetic).
inline Eval eval_european(const PayoffParams& p, double z) noexcept {
  const double st = p.s0 * std::exp(p.terminal.drift + p.terminal.vol * z);
  return {p.df * vanilla(st, p.k, p.style), p.df * st};
}

/// Path payoff from m normals z[0..m-1], multiplied by sign (+1, or -1 for the antithetic mirror).
inline Eval eval_path(const PayoffParams& p, const double* z, int m, double sign) noexcept {
  double ls = std::log(p.s0);
  double s = p.s0;
  double sum = 0.0, logsum = 0.0;
  bool alive = true;
  for (int j = 0; j < m; ++j) {
    ls += p.step.drift + p.step.vol * (sign * z[j]);
    logsum += ls;
    s = std::exp(ls);
    sum += s;
    if (s <= p.barrier) alive = false;
  }
  const double dm = static_cast<double>(m);
  switch (p.type) {
    case OptionType::Asian: {
      const double g = std::exp(logsum / dm);
      const double geo = p.df * vanilla(g, p.k, p.style);
      if (p.average == AsianAverage::Geometric) return {geo, p.df * s};
      return {p.df * vanilla(sum / dm, p.k, p.style), geo};
    }
    case OptionType::Barrier:
      return {alive ? p.df * vanilla(s, p.k, p.style) : 0.0, p.df * s};
    case OptionType::European:
    default:
      return {p.df * vanilla(s, p.k, p.style), p.df * s};
  }
}

}  // namespace mcpar
