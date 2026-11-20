#pragma once
// Baseline RNG for RQ3: per-thread std::mt19937_64 seeded with seed + rank*T + thread (the naive
// approach from the original proposal). Path ids are ignored, so results depend on (P, T) and on
// the dynamic schedule. Only used when config sim.rng == "mt19937".
#include <cstdint>
#include <random>
#include <utility>

#include "mcpar/normal.hpp"

namespace mcpar {

class MtNormalGen {
 public:
  MtNormalGen(std::uint64_t seed, NormalMethod method) : eng_(seed), method_(method) {}
  void begin_path(std::uint64_t /*path_id*/) noexcept {}
  void set_block(std::uint32_t /*b*/) noexcept {}
  std::pair<double, double> next_pair() {
    return uniforms_to_normals(u01(), u01(), method_);
  }

 private:
  double u01() {
    const std::uint64_t x = eng_() >> 12;
    return (static_cast<double>(x) + 0.5) * 0x1.0p-52;
  }
  std::mt19937_64 eng_;
  NormalMethod method_;
};

}  // namespace mcpar
