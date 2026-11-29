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

using namespace std;

namespace mcpar {

using json = nlohmann::json;

/// Thrown for any invalid user input; the CLI maps it to exit code 2.
struct ConfigError : runtime_error {
  using runtime_error::runtime_error;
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
  optional<double> barrier;  // down-and-out level (barrier options only)
};

struct SimCfg {
  uint64_t paths = 1'000'000;
  uint64_t seed = 42;
  uint64_t chunk_size = 65536;
  RngKind rng = RngKind::Philox;
  NormalMethod normal = NormalMethod::BoxMuller;
  bool antithetic = false;
  bool control_variate = false;
  bool deterministic = false;
};

struct AssetCfg {
  string name;
  double s0 = 100.0, mu = 0.05, sigma = 0.2;
};

struct VarCfg {
  vector<AssetCfg> assets;
  vector<double> weights;                   // units held of each asset
  vector<vector<double>> correlation;  // M x M, symmetric positive definite
  double horizon = 1.0 / 252.0;                  // years
  double confidence = 0.99;
  int bins = 4096;
  bool refine = true;
  bool exact_reference = false;
  uint64_t pilot_paths = 100'000;
};

struct Config {
  Task task = Task::Price;
  ModelCfg model;
  OptionCfg option;
  SimCfg sim;
  optional<VarCfg> var;
  int convergence_points = 20;
  json raw;  // the input as given (echoed in results)
};

Config parse_config(const json& j);  // throws ConfigError

string to_string(OptionType t);
string to_string(OptionStyle s);
string to_string(RngKind r);
string to_string(NormalMethod m);

}  // namespace mcpar
