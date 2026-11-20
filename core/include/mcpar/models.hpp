#pragma once
// GBM and correlated multi-asset GBM.
#include <cmath>
#include <stdexcept>
#include <vector>

namespace mcpar {

/// Precomputed constants for S_{t+dt} = S_t * exp(drift + vol * Z).
struct GbmStep {
  double drift = 0.0;  // (r - sigma^2/2) dt
  double vol = 0.0;    // sigma sqrt(dt)
  GbmStep() = default;
  GbmStep(double r, double sigma, double dt) : drift((r - 0.5 * sigma * sigma) * dt), vol(sigma * std::sqrt(dt)) {}
};

/// Lower-triangular Cholesky factor (row-major M x M) of a symmetric positive-definite matrix.
/// Throws std::invalid_argument if the matrix is not positive definite.
inline std::vector<double> cholesky(const std::vector<std::vector<double>>& a) {
  const std::size_t m = a.size();
  std::vector<double> l(m * m, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double s = a[i][j];
      for (std::size_t k = 0; k < j; ++k) s -= l[i * m + k] * l[j * m + k];
      if (i == j) {
        if (s <= 1e-14) throw std::invalid_argument("correlation matrix is not positive definite");
        l[i * m + i] = std::sqrt(s);
      } else {
        l[i * m + j] = s / l[j * m + j];
      }
    }
  }
  return l;
}

}  // namespace mcpar
