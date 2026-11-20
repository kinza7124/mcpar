#pragma once
// Philox4x32-10 counter-based RNG (Salmon, Moraes, Dror, Shaw, SC'11; Random123).
// Random numbers for a path depend only on (seed, path_id, block, stream).
#include <array>
#include <cstdint>
#include <utility>

#include "mcpar/normal.hpp"

namespace mcpar {

using Philox4x32Ctr = std::array<std::uint32_t, 4>;
using Philox4x32Key = std::array<std::uint32_t, 2>;

namespace detail {
inline constexpr std::uint32_t kPhiloxM0 = 0xD2511F53u;
inline constexpr std::uint32_t kPhiloxM1 = 0xCD9E8D57u;
inline constexpr std::uint32_t kPhiloxW0 = 0x9E3779B9u;
inline constexpr std::uint32_t kPhiloxW1 = 0xBB67AE85u;

constexpr Philox4x32Ctr philox_round(const Philox4x32Ctr& c, const Philox4x32Key& k) noexcept {
  const std::uint64_t p0 = static_cast<std::uint64_t>(kPhiloxM0) * c[0];
  const std::uint64_t p1 = static_cast<std::uint64_t>(kPhiloxM1) * c[2];
  const auto hi0 = static_cast<std::uint32_t>(p0 >> 32), lo0 = static_cast<std::uint32_t>(p0);
  const auto hi1 = static_cast<std::uint32_t>(p1 >> 32), lo1 = static_cast<std::uint32_t>(p1);
  return {hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0};
}
}  // namespace detail

/// Philox4x32 with R rounds (R=10 is the standard, crush-resistant variant).
template <int R = 10>
constexpr Philox4x32Ctr philox4x32(Philox4x32Ctr ctr, Philox4x32Key key) noexcept {
  for (int i = 0; i < R; ++i) {
    if (i > 0) {
      key[0] += detail::kPhiloxW0;
      key[1] += detail::kPhiloxW1;
    }
    ctr = detail::philox_round(ctr, key);
  }
  return ctr;
}

/// Two uint32 -> uniform in the open interval (0,1).
/// Uses the top 52 bits plus a half-ulp offset: u = (x + 0.5) * 2^-52, so 0 and 1 are impossible
/// and every value is exactly representable (see docs/DECISIONS.md D3).
constexpr double u01_open(std::uint32_t hi, std::uint32_t lo) noexcept {
  const std::uint64_t x = ((static_cast<std::uint64_t>(hi) << 32) | lo) >> 12;
  return (static_cast<double>(x) + 0.5) * 0x1.0p-52;
}

/// Per-path normal generator over Philox. begin_path(id) resets the block counter; each
/// next_pair() consumes one Philox call (block_index = 0,1,2,...) and yields two N(0,1).
class PhiloxNormalGen {
 public:
  PhiloxNormalGen(std::uint64_t seed, NormalMethod method, std::uint32_t stream = 0) noexcept
      : key_{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32)},
        method_(method), stream_(stream) {}

  void begin_path(std::uint64_t path_id) noexcept {
    path_ = path_id;
    block_ = 0;
  }
  void set_block(std::uint32_t b) noexcept { block_ = b; }

  std::pair<double, double> next_pair() noexcept {
    const Philox4x32Ctr r = philox4x32<10>(
        {static_cast<std::uint32_t>(path_), static_cast<std::uint32_t>(path_ >> 32), block_++, stream_}, key_);
    const double u1 = u01_open(r[0], r[1]);
    const double u2 = u01_open(r[2], r[3]);
    return uniforms_to_normals(u1, u2, method_);
  }

 private:
  Philox4x32Key key_;
  NormalMethod method_;
  std::uint32_t stream_;
  std::uint64_t path_ = 0;
  std::uint32_t block_ = 0;
};

}  // namespace mcpar
