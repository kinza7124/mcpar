#include "mcpar/config.hpp"

#include <cmath>
#include <set>

#include "mcpar/models.hpp"

namespace mcpar {
namespace {

[[noreturn]] void fail(const std::string& msg) { throw ConfigError(msg); }

const json& require_obj(const json& j, const char* key) {
  if (!j.contains(key) || !j.at(key).is_object()) fail(std::string("missing or non-object field '") + key + "'");
  return j.at(key);
}

void check_keys(const json& j, const std::string& where, const std::set<std::string>& allowed) {
  for (auto it = j.begin(); it != j.end(); ++it)
    if (!allowed.count(it.key())) fail("unknown field '" + where + "." + it.key() + "'");
}

double get_num(const json& j, const std::string& where, const char* key, std::optional<double> def = {}) {
  if (!j.contains(key) || j.at(key).is_null()) {
    if (def) return *def;
    fail("missing required field '" + where + "." + key + "'");
  }
  const json& v = j.at(key);
  if (!v.is_number()) fail("field '" + where + "." + key + "' must be a number");
  const double d = v.get<double>();
  if (!std::isfinite(d)) fail("field '" + where + "." + key + "' must be finite");
  return d;
}

std::uint64_t get_u64(const json& j, const std::string& where, const char* key, std::uint64_t def) {
  if (!j.contains(key) || j.at(key).is_null()) return def;
  const json& v = j.at(key);
  if (v.is_number_unsigned()) return v.get<std::uint64_t>();
  if (v.is_number_integer()) {
    if (v.get<std::int64_t>() < 0) fail("field '" + where + "." + key + "' must be >= 0");
    return static_cast<std::uint64_t>(v.get<std::int64_t>());
  }
  if (v.is_number_float()) {  // accept 1e9 written as float if it is integral
    const double d = v.get<double>();
    if (d < 0 || d != std::floor(d) || d > 1.8e19) fail("field '" + where + "." + key + "' must be a non-negative integer");
    return static_cast<std::uint64_t>(d);
  }
  fail("field '" + where + "." + key + "' must be an integer");
}

bool get_bool(const json& j, const std::string& where, const char* key, bool def) {
  if (!j.contains(key) || j.at(key).is_null()) return def;
  if (!j.at(key).is_boolean()) fail("field '" + where + "." + key + "' must be true/false");
  return j.at(key).get<bool>();
}

std::string get_str(const json& j, const std::string& where, const char* key, const std::string& def) {
  if (!j.contains(key) || j.at(key).is_null()) return def;
  if (!j.at(key).is_string()) fail("field '" + where + "." + key + "' must be a string");
  return j.at(key).get<std::string>();
}

ModelCfg parse_model(const json& j) {
  check_keys(j, "model", {"type", "s0", "r", "sigma", "T"});
  if (get_str(j, "model", "type", "gbm") != "gbm") fail("model.type must be \"gbm\"");
  ModelCfg m;
  m.s0 = get_num(j, "model", "s0");
  m.r = get_num(j, "model", "r");
  m.sigma = get_num(j, "model", "sigma");
  m.T = get_num(j, "model", "T");
  if (m.s0 <= 0) fail("model.s0 must be > 0");
  if (m.sigma < 0) fail("model.sigma must be >= 0 (got negative volatility)");
  if (m.sigma > 5) fail("model.sigma must be <= 5");
  if (m.T <= 0) fail("model.T must be > 0");
  if (std::fabs(m.r) > 1) fail("model.r must be in [-1, 1]");
  return m;
}

OptionCfg parse_option(const json& j) {
  check_keys(j, "option", {"type", "style", "strike", "steps", "barrier", "average"});
  OptionCfg o;
  const std::string type = get_str(j, "option", "type", "european");
  if (type == "european") o.type = OptionType::European;
  else if (type == "asian") o.type = OptionType::Asian;
  else if (type == "barrier") o.type = OptionType::Barrier;
  else fail("option.type must be one of european|asian|barrier");
  const std::string style = get_str(j, "option", "style", "call");
  if (style == "call") o.style = OptionStyle::Call;
  else if (style == "put") o.style = OptionStyle::Put;
  else fail("option.style must be call|put");
  const std::string avg = get_str(j, "option", "average", "arithmetic");
  if (avg == "arithmetic") o.average = AsianAverage::Arithmetic;
  else if (avg == "geometric") o.average = AsianAverage::Geometric;
  else fail("option.average must be arithmetic|geometric");
  o.strike = get_num(j, "option", "strike");
  if (o.strike < 0) fail("option.strike must be >= 0");
  const std::uint64_t steps = get_u64(j, "option", "steps", o.type == OptionType::European ? 1 : 12);
  if (steps < 1 || steps > 100000) fail("option.steps must be in [1, 100000]");
  o.steps = static_cast<int>(steps);
  if (j.contains("barrier") && !j.at("barrier").is_null()) o.barrier = get_num(j, "option", "barrier");
  if (o.type == OptionType::European && o.steps != 1) fail("option.steps must be 1 for a european option");
  if (o.type == OptionType::European && o.barrier) fail("option.barrier is only valid for type \"barrier\"");
  if (o.type == OptionType::Asian && o.barrier) fail("option.barrier is only valid for type \"barrier\"");
  if (o.type == OptionType::Barrier) {
    if (!o.barrier) fail("barrier option requires option.barrier");
    if (*o.barrier <= 0) fail("option.barrier must be > 0");
    if (o.style != OptionStyle::Call) fail("only down-and-out calls are supported (option.style must be call)");
  }
  return o;
}

SimCfg parse_sim(const json& j) {
  check_keys(j, "sim", {"paths", "seed", "chunk_size", "rng", "normal", "variance_reduction", "deterministic"});
  SimCfg s;
  if (!j.contains("paths")) fail("missing required field 'sim.paths'");
  s.paths = get_u64(j, "sim", "paths", 0);
  if (s.paths == 0) fail("sim.paths must be >= 1");
  s.seed = get_u64(j, "sim", "seed", 42);
  s.chunk_size = get_u64(j, "sim", "chunk_size", 65536);
  if (s.chunk_size == 0) fail("sim.chunk_size must be >= 1");
  if (s.chunk_size > (1ull << 30)) fail("sim.chunk_size must be <= 2^30");
  const std::string rng = get_str(j, "sim", "rng", "philox");
  if (rng == "philox") s.rng = RngKind::Philox;
  else if (rng == "mt19937") s.rng = RngKind::Mt19937;
  else fail("sim.rng must be philox|mt19937");
  const std::string nm = get_str(j, "sim", "normal", "box_muller");
  if (nm == "box_muller") s.normal = NormalMethod::BoxMuller;
  else if (nm == "inverse_cdf") s.normal = NormalMethod::InverseCdf;
  else fail("sim.normal must be box_muller|inverse_cdf");
  if (j.contains("variance_reduction") && !j.at("variance_reduction").is_null()) {
    const json& vr = j.at("variance_reduction");
    if (!vr.is_array()) fail("sim.variance_reduction must be an array of strings");
    for (const auto& e : vr) {
      if (!e.is_string()) fail("sim.variance_reduction must be an array of strings");
      const auto v = e.get<std::string>();
      if (v == "antithetic") s.antithetic = true;
      else if (v == "control_variate") s.control_variate = true;
      else if (v == "none") {}
      else fail("unknown variance_reduction '" + v + "' (allowed: antithetic, control_variate)");
    }
  }
  if (s.antithetic && s.paths < 2) fail("antithetic variates need sim.paths >= 2");
  s.deterministic = get_bool(j, "sim", "deterministic", false);
  return s;
}

VarCfg parse_var(const json& j) {
  check_keys(j, "var", {"assets", "weights", "correlation", "horizon", "confidence", "bins", "refine",
                        "exact_reference", "pilot_paths"});
  VarCfg v;
  if (!j.contains("assets") || !j.at("assets").is_array() || j.at("assets").empty())
    fail("var.assets must be a non-empty array");
  for (const auto& a : j.at("assets")) {
    if (!a.is_object()) fail("each var.assets entry must be an object");
    check_keys(a, "var.assets[]", {"name", "s0", "mu", "sigma"});
    AssetCfg as;
    as.name = get_str(a, "var.assets[]", "name", "asset" + std::to_string(v.assets.size()));
    as.s0 = get_num(a, "var.assets[]", "s0");
    as.mu = get_num(a, "var.assets[]", "mu", 0.0);
    as.sigma = get_num(a, "var.assets[]", "sigma");
    if (as.s0 <= 0) fail("var.assets[].s0 must be > 0");
    if (as.sigma < 0) fail("var.assets[].sigma must be >= 0 (got negative volatility)");
    v.assets.push_back(as);
  }
  const std::size_t m = v.assets.size();
  if (m > 64) fail("at most 64 assets are supported");
  if (!j.contains("weights") || !j.at("weights").is_array() || j.at("weights").size() != m)
    fail("var.weights must be an array with one entry per asset");
  for (const auto& w : j.at("weights")) {
    if (!w.is_number()) fail("var.weights entries must be numbers");
    v.weights.push_back(w.get<double>());
  }
  if (j.contains("correlation") && !j.at("correlation").is_null()) {
    const json& c = j.at("correlation");
    if (!c.is_array() || c.size() != m) fail("var.correlation must be an M x M matrix");
    for (const auto& row : c) {
      if (!row.is_array() || row.size() != m) fail("var.correlation must be an M x M matrix");
      std::vector<double> r;
      for (const auto& x : row) {
        if (!x.is_number()) fail("var.correlation entries must be numbers");
        r.push_back(x.get<double>());
      }
      v.correlation.push_back(r);
    }
    for (std::size_t a = 0; a < m; ++a) {
      if (std::fabs(v.correlation[a][a] - 1.0) > 1e-12) fail("var.correlation diagonal must be 1");
      for (std::size_t b = 0; b < m; ++b) {
        if (std::fabs(v.correlation[a][b] - v.correlation[b][a]) > 1e-12) fail("var.correlation must be symmetric");
        if (std::fabs(v.correlation[a][b]) > 1.0) fail("var.correlation entries must be in [-1, 1]");
      }
    }
  } else {
    v.correlation.assign(m, std::vector<double>(m, 0.0));
    for (std::size_t a = 0; a < m; ++a) v.correlation[a][a] = 1.0;
  }
  v.horizon = get_num(j, "var", "horizon", 1.0 / 252.0);
  if (v.horizon <= 0) fail("var.horizon must be > 0 (years)");
  v.confidence = get_num(j, "var", "confidence", 0.99);
  if (!(v.confidence > 0.5 && v.confidence < 1.0)) fail("var.confidence must be in (0.5, 1)");
  const std::uint64_t bins = get_u64(j, "var", "bins", 4096);
  if (bins < 16 || bins > (1u << 22)) fail("var.bins must be in [16, 4194304]");
  v.bins = static_cast<int>(bins);
  v.refine = get_bool(j, "var", "refine", true);
  v.exact_reference = get_bool(j, "var", "exact_reference", false);
  v.pilot_paths = get_u64(j, "var", "pilot_paths", 100000);
  if (v.pilot_paths < 1000) fail("var.pilot_paths must be >= 1000");
  return v;
}

}  // namespace

Config parse_config(const json& j) {
  if (!j.is_object()) fail("config must be a JSON object");
  check_keys(j, "", {"task", "model", "option", "sim", "var", "output"});
  Config c;
  c.raw = j;
  const std::string task = get_str(j, "", "task", "price");
  if (task == "price") c.task = Task::Price;
  else if (task == "var") c.task = Task::Var;
  else fail("task must be price|var");
  c.sim = parse_sim(require_obj(j, "sim"));
  if (c.task == Task::Price) {
    c.model = parse_model(require_obj(j, "model"));
    c.option = parse_option(require_obj(j, "option"));
    if (j.contains("var") && !j.at("var").is_null()) fail("'var' must be null for task \"price\"");
  } else {
    c.var = parse_var(require_obj(j, "var"));
    if (c.sim.antithetic || c.sim.control_variate) fail("variance_reduction is not supported for task \"var\"");
    if (c.var->exact_reference && c.sim.paths > 10'000'000) fail("var.exact_reference requires sim.paths <= 1e7");
    if (c.var->refine && c.sim.rng != RngKind::Philox)
      fail("var.refine re-simulates the same path ids and requires sim.rng = \"philox\"");
    try {
      (void)cholesky(c.var->correlation);
    } catch (const std::invalid_argument&) {
      fail("var.correlation is not positive definite");
    }
  }
  if (j.contains("output") && j.at("output").is_object()) {
    const auto pts = get_u64(j.at("output"), "output", "convergence_points", 20);
    if (pts > 1000) fail("output.convergence_points must be <= 1000");
    c.convergence_points = static_cast<int>(pts);
  }
  return c;
}

std::string to_string(OptionType t) {
  switch (t) {
    case OptionType::European: return "european";
    case OptionType::Asian: return "asian";
    case OptionType::Barrier: return "barrier";
  }
  return "?";
}
std::string to_string(OptionStyle s) { return s == OptionStyle::Call ? "call" : "put"; }
std::string to_string(RngKind r) { return r == RngKind::Philox ? "philox" : "mt19937"; }
std::string to_string(NormalMethod m) { return m == NormalMethod::BoxMuller ? "box_muller" : "inverse_cdf"; }

}  // namespace mcpar
