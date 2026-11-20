// mcpricer: hybrid MPI + OpenMP Monte Carlo pricer / VaR engine.
//   mpirun -np <P> mcpricer --config cfg.json [--threads T] [--out result.json] [--quiet] [--verbose]
// Exit codes: 0 ok, 2 invalid config / arguments, 3 runtime or MPI error.
#include <mpi.h>
#include <omp.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>

#include "mcpar/config.hpp"
#include "mcpar/engine.hpp"

namespace {

constexpr int kExitOk = 0, kExitConfig = 2, kExitRuntime = 3;

struct Args {
  std::string config = "-";
  std::string out;
  int threads = 0;
  bool quiet = false, verbose = false;
};

void usage() {
  std::cerr << "usage: mcpricer --config <file|-> [--threads T] [--out result.json] [--quiet] [--verbose]\n";
}

/// Returns empty string on success, otherwise an error message.
std::string parse_args(int argc, char** argv, Args& a) {
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&](const char* name) -> std::string {
      if (i + 1 >= argc) throw std::string("missing value for ") + name;
      return argv[++i];
    };
    try {
      if (s == "--config" || s == "-c") a.config = next("--config");
      else if (s == "--out" || s == "-o") a.out = next("--out");
      else if (s == "--threads" || s == "-t") {
        const std::string v = next("--threads");
        std::size_t pos = 0;
        a.threads = std::stoi(v, &pos);
        if (pos != v.size() || a.threads < 1 || a.threads > 1024) return "--threads must be an integer in [1, 1024]";
      } else if (s == "--quiet" || s == "-q") a.quiet = true;
      else if (s == "--verbose" || s == "-v") a.verbose = true;
      else if (s == "--help" || s == "-h") return "help";
      else return "unknown argument '" + s + "'";
    } catch (const std::string& e) {
      return e;
    } catch (const std::exception&) {
      return "--threads must be an integer";
    }
  }
  return "";
}

void emit_error(int rank, const std::string& kind, const std::string& msg, const Args& a) {
  if (rank != 0) return;
  const mcpar::json j = {{"status", "error"}, {"error", {{"type", kind}, {"message", msg}}}};
  std::cout << j.dump(2) << std::endl;
  if (!a.out.empty()) std::ofstream(a.out) << j.dump(2) << "\n";
  if (!a.quiet) std::cerr << "mcpricer: " << kind << ": " << msg << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  int provided = 0;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
    std::cerr << "mcpricer: MPI_Init_thread failed\n";
    return kExitRuntime;
  }
  mcpar::RunContext ctx;
  MPI_Comm_rank(MPI_COMM_WORLD, &ctx.rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ctx.nranks);

  Args args;
  const std::string aerr = parse_args(argc, argv, args);
  if (!aerr.empty()) {
    if (ctx.rank == 0) usage();
    if (aerr != "help") emit_error(ctx.rank, "invalid_arguments", aerr, args);
    MPI_Finalize();
    return aerr == "help" ? kExitOk : kExitConfig;
  }
  if (args.threads > 0) omp_set_num_threads(args.threads);
  ctx.threads = omp_get_max_threads();

  // Rank 0 reads the config (file or stdin) and broadcasts the text.
  std::string text;
  int read_ok = 1;
  if (ctx.rank == 0) {
    if (args.config == "-") {
      text.assign(std::istreambuf_iterator<char>(std::cin), {});
    } else {
      std::ifstream f(args.config);
      if (!f) read_ok = 0;
      else text.assign(std::istreambuf_iterator<char>(f), {});
    }
  }
  MPI_Bcast(&read_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (!read_ok) {
    emit_error(ctx.rank, "invalid_config", "cannot open config file '" + args.config + "'", args);
    MPI_Finalize();
    return kExitConfig;
  }
  unsigned long long len = text.size();
  MPI_Bcast(&len, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  text.resize(len);
  MPI_Bcast(text.data(), static_cast<int>(len), MPI_CHAR, 0, MPI_COMM_WORLD);

  mcpar::Config cfg;
  try {
    cfg = mcpar::parse_config(mcpar::json::parse(text));
  } catch (const mcpar::json::parse_error& e) {
    emit_error(ctx.rank, "invalid_config", std::string("invalid JSON: ") + e.what(), args);
    MPI_Finalize();
    return kExitConfig;
  } catch (const mcpar::ConfigError& e) {
    emit_error(ctx.rank, "invalid_config", e.what(), args);
    MPI_Finalize();
    return kExitConfig;
  }

  if (args.verbose)
    std::cerr << "[rank " << ctx.rank << "/" << ctx.nranks << "] threads=" << ctx.threads << "\n";
  else if (!args.quiet && ctx.rank == 0)
    std::cerr << "mcpricer: " << (cfg.task == mcpar::Task::Price ? "price" : "var") << " paths=" << cfg.sim.paths
              << " ranks=" << ctx.nranks << " threads=" << ctx.threads << "\n";

  try {
    mcpar::json out = mcpar::run_task(cfg, ctx);
    if (ctx.rank == 0) {
      const std::string s = out.dump(2);
      std::cout << s << std::endl;
      if (!args.out.empty()) {
        std::ofstream f(args.out);
        if (!f) throw std::runtime_error("cannot write --out file '" + args.out + "'");
        f << s << "\n";
      }
    }
  } catch (const std::exception& e) {
    emit_error(ctx.rank, "runtime_error", e.what(), args);
    MPI_Finalize();
    return kExitRuntime;
  }
  MPI_Finalize();
  return kExitOk;
}
