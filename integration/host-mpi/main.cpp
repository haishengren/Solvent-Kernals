// A host-side MPI example. Every rank has the same physical request; each
// computes a different set of Hessian columns on its own local backend.
#include <SolventKernals/SolventKernals.hpp>
#include <SolventKernals/Cpu.hpp>
#include <SolventKernals/HessianWork.hpp>
#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sk = SolventKernals;
namespace {
struct Options {
  std::string worker{"cpu"};
  bool check{false};
};

Options arguments(int argc, char** argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--worker" && i + 1 < argc) opts.worker = argv[++i];
    else if (arg == "--check") opts.check = true;
    else throw std::invalid_argument("usage: host_hessian [--worker cpu|kokkos-cpu|cuda|hip|sycl] [--check]");
  }
  return opts;
}

sk::Accelerator accelerator_for(const std::string& name) {
  if (name == "cpu" || name == "kokkos-cpu") return sk::Accelerator::CPU;
  if (name == "cuda") return sk::Accelerator::CUDA;
  if (name == "hip") return sk::Accelerator::HIP;
  if (name == "sycl") return sk::Accelerator::SYCL;
  throw std::invalid_argument("unknown worker: " + name);
}

sk::SolvationRequest physical_request() {
  sk::SolvationRequest request;
  request.molecule.atoms = {{6, 0.4, 1.6, {-0.7, 0.12, -0.18}},
                            {1,-0.3, 1.2, { 0.9,-0.13,  0.25}}};
  request.solvent = sk::solvent_parameters("water");
  request.model = sk::ModelKind::IEFPCM;
  request.derivatives = sk::DerivativeLevel::Hessian;
  return request;
}

void run(const Options& opts, sk::Accelerator accelerator, int rank, int ranks) {
  auto local = physical_request();  // Constant example; a real host supplies the input to all workers.
  const bool serial = opts.worker == "cpu";
  local.parallel.backend = serial ? sk::ParallelBackend::Serial : sk::ParallelBackend::Kokkos;
  local.parallel.accelerator = accelerator;
  sk::HessianPlan plan(local);
  const int n = static_cast<int>(plan.size());  // Six Cartesian columns in this example.
  std::optional<sk::HessianAssembly> matrix;
  if (rank == 0) matrix.emplace(plan);

  constexpr int id_tag = 1, data_tag = 2;
  int local_count = 0;
  for (int j = rank; j < n; j += ranks) {  // Example ownership policy, not part of the library.
    const auto column = plan.evaluate_column(j);
    if (rank == 0) {
      matrix->add(column.index, column.values);
    } else {
      const std::uint64_t id = column.index;
      MPI_Send(&id, 1, MPI_UINT64_T, 0, id_tag, MPI_COMM_WORLD);
      MPI_Send(column.values.data(), n, MPI_DOUBLE, 0, data_tag, MPI_COMM_WORLD);
    }
    ++local_count;
  }
  std::printf("rank=%d worker=%s execution=%s columns=%d\n", rank, opts.worker.c_str(),
              serial ? "serial-reference" : Kokkos::DefaultExecutionSpace::name(), local_count);
  if (rank != 0) return;

  // Receive by identity, not arrival order. MPI types rather than C++ object
  // bytes let CPU and accelerator binaries exchange the same column payload.
  std::vector<double> values(n);
  for (int received = local_count; received < n; ++received) {
    std::uint64_t id;
    MPI_Status status;
    MPI_Recv(&id, 1, MPI_UINT64_T, MPI_ANY_SOURCE, id_tag, MPI_COMM_WORLD, &status);
    MPI_Recv(values.data(), n, MPI_DOUBLE, status.MPI_SOURCE, data_tag, MPI_COMM_WORLD, &status);
    int count;
    MPI_Get_count(&status, MPI_DOUBLE, &count);
    if (count != n) throw std::runtime_error("incomplete Hessian column");
    matrix->add(id, values);
  }
  const auto hessian = matrix->finish();  // Row-major, symmetric, eV/Å².
  std::cout << "hessian=" << n << 'x' << n << " ranks=" << ranks << '\n';
  if (opts.check) {
    // Verification only. Real production runs do not repeat the Hessian.
    const auto baseline = sk::evaluate_cpu(physical_request());
    if (!baseline.converged || baseline.hessian.size() != hessian.size())
      throw std::runtime_error("invalid one-process reference");
    double error = 0;
    for (std::size_t i = 0; i < hessian.size(); ++i) {
      const double diff = std::abs(baseline.hessian[i] - hessian[i]);
      if (!std::isfinite(diff)) throw std::runtime_error("nonfinite Hessian comparison");
      error = std::max(error, diff);
    }
    std::cout << "max_abs_difference_eV_per_A2=" << error << '\n';
    if (error > 1e-6) throw std::runtime_error("Hessian differs from the one-process reference");
  }
}
} // namespace

int main(int argc, char** argv) {
  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    if (provided < MPI_THREAD_FUNNELED)
      throw std::runtime_error("MPI_THREAD_FUNNELED is required for Kokkos workers");
    const auto options = arguments(argc, argv);
    const auto accelerator = accelerator_for(options.worker);
    if (options.worker == "cpu") {
      run(options, accelerator, rank, ranks);
    } else {
      // The host selects its device using the local Kokkos environment.
      Kokkos::ScopeGuard runtime;
      run(options, accelerator, rank, ranks);
    }
  } catch (const std::exception& e) {
    std::cerr << "rank " << rank << ": " << e.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);  // Do not strand peers in a pending receive.
    return 1;
  }
  MPI_Finalize();
  return 0;
}
