#pragma once
// JSON config structs and validation (spec section 7.1).
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "mcpar/blackscholes.hpp"
#include "mcpar/normal.hpp"

namespace mcpar {

using json = nlohmann::json;

/// Thrown for any invalid user input; the CLI maps it to exit code 2.
struct ConfigError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class Task { Price, Var };
enum class OptionType { European, Asian, Barrier };
enum class AsianAverage { Arithmetic, Geometric };
enum class RngKind { Philox, Mt19937 };

struct ModelCfg {
  double s0 = 100.0, r = 0.05, sigma = 0.2, T = 1.0;
};

struct OptionCfg {
  OptionType type = OptionType::European;
  OptionStyle style = OptionStyle::Call;
  AsianAverage average = AsianAverage::Arithmetic;
  double strike = 100.0;
  int steps = 1;
  std::optional<double> barrier;  // down-and-out level (barrier options only)
};

struct SimCfg {
  std::uint64_t paths = 1'000'000;
  std::uint64_t seed = 42;
  std::uint64_t chunk_size = 65536;
  RngKind rng = RngKind::Philox;
  NormalMethod normal = NormalMethod::BoxMuller;
  bool antithetic = false;
  bool control_variate = false;
  bool deterministic = false;
};

struct AssetCfg {
  std::string name;
  double s0 = 100.0, mu = 0.05, sigma = 0.2;
};

struct VarCfg {
  std::vector<AssetCfg> assets;
  std::vector<double> weights;                   // units held of each asset
  std::vector<std::vector<double>> correlation;  // M x M, symmetric positive definite
  double horizon = 1.0 / 252.0;                  // years
  double confidence = 0.99;
  int bins = 4096;
  bool refine = true;
  bool exact_reference = false;
  std::uint64_t pilot_paths = 100'000;
};

struct Config {
  Task task = Task::Price;
  ModelCfg model;
  OptionCfg option;
  SimCfg sim;
  std::optional<VarCfg> var;
  int convergence_points = 20;
  json raw;  // the input as given (echoed in results)
};

Config parse_config(const json& j);  // throws ConfigError

std::string to_string(OptionType t);
std::string to_string(OptionStyle s);
std::string to_string(RngKind r);
std::string to_string(NormalMethod m);

}  // namespace mcpar
