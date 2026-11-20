// mcrng: dump raw Philox uniforms (as little-endian doubles) for stream-quality tests (RQ3d).
//   mcrng <seed> <first_path> <n_paths> [block]
// For each path id i in [first, first+n): writes the two uniforms of Philox block `block`.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "mcpar/rng_philox.hpp"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: mcrng <seed> <first_path> <n_paths> [block]\n");
    return 2;
  }
  const auto seed = std::strtoull(argv[1], nullptr, 10);
  const auto first = std::strtoull(argv[2], nullptr, 10);
  const auto n = std::strtoull(argv[3], nullptr, 10);
  const auto block = static_cast<std::uint32_t>(argc > 4 ? std::strtoul(argv[4], nullptr, 10) : 0);
  const mcpar::Philox4x32Key key{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32)};
  std::vector<double> buf;
  buf.reserve(1 << 16);
  for (unsigned long long i = first; i < first + n; ++i) {
    const auto r = mcpar::philox4x32<10>(
        {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i >> 32), block, 0u}, key);
    buf.push_back(mcpar::u01_open(r[0], r[1]));
    buf.push_back(mcpar::u01_open(r[2], r[3]));
    if (buf.size() >= (1 << 16)) {
      std::fwrite(buf.data(), sizeof(double), buf.size(), stdout);
      buf.clear();
    }
  }
  std::fwrite(buf.data(), sizeof(double), buf.size(), stdout);
  return 0;
}
