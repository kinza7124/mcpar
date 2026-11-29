#pragma once
// Philox4x32-10 counter-based random number generator (Salmon et al., SC'11; Random123).
//
// Idea: instead of a generator with hidden state, random numbers are a fixed scrambling function
// of a counter. We put the path id into the counter, so the numbers of path i depend only on
// (seed, i), not on which rank or thread simulates the path. That makes results reproducible.
#include <array>
#include <cstdint>
#include <utility>

#include "mcpar/normal.hpp"

using namespace std;

namespace mcpar {

using Philox4x32Ctr = array<uint32_t, 4>;  // 128-bit counter (the input)
using Philox4x32Key = array<uint32_t, 2>;  // 64-bit key (the seed)

// Constants from the Philox paper.
const uint32_t kPhiloxM0 = 0xD2511F53u, kPhiloxM1 = 0xCD9E8D57u;  // round multipliers
const uint32_t kPhiloxW0 = 0x9E3779B9u, kPhiloxW1 = 0xBB67AE85u;  // key increments ("Weyl")

// One Philox round: two 32x32 -> 64-bit multiplications, then swap and XOR with the key.
inline Philox4x32Ctr philox_round(const Philox4x32Ctr& c, const Philox4x32Key& k) {
  const uint64_t p0 = uint64_t(kPhiloxM0) * c[0];
  const uint64_t p1 = uint64_t(kPhiloxM1) * c[2];
  const uint32_t hi0 = p0 >> 32, lo0 = p0;
  const uint32_t hi1 = p1 >> 32, lo1 = p1;
  return {hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0};
}

// Philox with R rounds (we always use R = 10, the standard version). Returns 4 random words.
template <int R = 10>
Philox4x32Ctr philox4x32(Philox4x32Ctr ctr, Philox4x32Key key) {
  for (int i = 0; i < R; ++i) {
    if (i > 0) {  // the key changes a little between rounds
      key[0] += kPhiloxW0;
      key[1] += kPhiloxW1;
    }
    ctr = philox_round(ctr, key);
  }
  return ctr;
}

// Two 32-bit words -> one uniform number strictly between 0 and 1.
// Take the top 52 bits as an integer x and return (x + 0.5) / 2^52, so 0 and 1 never occur
// (log(0) in Box-Muller would be infinite).
inline double u01_open(uint32_t hi, uint32_t lo) {
  const uint64_t x = ((uint64_t(hi) << 32) | lo) >> 12;
  return (double(x) + 0.5) * 0x1.0p-52;
}

// Normal random numbers for one path at a time.
//   begin_path(i): start path i (block counter back to 0)
//   next_pair():   one Philox call with counter (low 32 bits of i, high 32 bits of i, block, 0)
//                  -> 4 words -> 2 uniforms -> 2 standard normals.
class PhiloxNormalGen {
 public:
  PhiloxNormalGen(uint64_t seed, NormalMethod method)
      : key_{uint32_t(seed), uint32_t(seed >> 32)}, method_(method) {}

  void begin_path(uint64_t path_id) {
    path_ = path_id;
    block_ = 0;
  }

  pair<double, double> next_pair() {
    const Philox4x32Ctr r = philox4x32<10>({uint32_t(path_), uint32_t(path_ >> 32), block_++, 0}, key_);
    const double u1 = u01_open(r[0], r[1]);
    const double u2 = u01_open(r[2], r[3]);
    return uniforms_to_normals(u1, u2, method_);
  }

 private:
  Philox4x32Key key_;
  NormalMethod method_;
  uint64_t path_ = 0;   // current path id
  uint32_t block_ = 0;  // how many pairs this path has used so far
};

}  // namespace mcpar
