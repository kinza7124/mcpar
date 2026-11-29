#pragma once
// GBM and correlated multi-asset GBM.
#include <cmath>
#include <stdexcept>
#include <vector>

using namespace std;

namespace mcpar {

/// Precomputed constants for S_{t+dt} = S_t * exp(drift + vol * Z).
struct GbmStep {
  double drift = 0.0;  // (r - sigma^2/2) dt
  double vol = 0.0;    // sigma sqrt(dt)
  GbmStep() = default;
  GbmStep(double r, double sigma, double dt) : drift((r - 0.5 * sigma * sigma) * dt), vol(sigma * sqrt(dt)) {}
};

/// Lower-triangular Cholesky factor (row-major M x M) of a symmetric positive-definite matrix.
/// Throws invalid_argument if the matrix is not positive definite.
inline vector<double> cholesky(const vector<vector<double>>& a) {
  const size_t m = a.size();
  vector<double> l(m * m, 0.0);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      double s = a[i][j];
      for (size_t k = 0; k < j; ++k) s -= l[i * m + k] * l[j * m + k];
      if (i == j) {
        if (s <= 1e-14) throw invalid_argument("correlation matrix is not positive definite");
        l[i * m + i] = sqrt(s);
      } else {
        l[i * m + j] = s / l[j * m + j];
      }
    }
  }
  return l;
}

}  // namespace mcpar
