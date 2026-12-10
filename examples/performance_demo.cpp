#include "libsolvent/libsolvent.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <exception>
#include <string>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace {
std::size_t peak_rss_bytes() {
#if defined(__unix__) || defined(__APPLE__)
  struct rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
    return static_cast<std::size_t>(usage.ru_maxrss);
#else
    return static_cast<std::size_t>(usage.ru_maxrss) * 1024u;
#endif
  }
#endif
  return 0;
}
}

int main(int argc, char** argv) {
  using namespace libsolvent;
  std::size_t grid = 32;
  std::size_t max_iterations = 200;
  std::size_t repeats = 1;
  bool force_serial = false;
  bool deterministic = false;
  bool disable_fft = false;
  ParallelOptions parallel;
  for (int i = 1; i < argc; ++i) {
    const std::string option(argv[i]);
    if (option == "--grid" && i + 1 < argc) grid = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    else if (option == "--iterations" && i + 1 < argc) max_iterations = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    else if (option == "--repeats" && i + 1 < argc) repeats = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    else if (option == "--serial") force_serial = true;
    else if (option == "--deterministic") deterministic = true;
    else if (option == "--no-fft") disable_fft = true;
    else if (option == "--accelerator" && i + 1 < argc)
      parallel.accelerator = accelerator_from_string(argv[++i]);
    else if (option == "--device" && i + 1 < argc)
      parallel.device_id = std::stoi(argv[++i]);
    else if (option == "--threads" && i + 1 < argc)
      parallel.threads_per_rank = std::stoi(argv[++i]);
  }

  if (force_serial) parallel.backend = ParallelBackend::Serial;
  parallel.deterministic = deterministic;
  try {
    initialize_parallel(parallel);
  } catch (const std::exception& error) {
    std::cerr << "parallel initialization failed: " << error.what() << '\n';
    return 2;
  }
  const auto capabilities = parallel_capabilities();
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  SolvationRequest request{water, solvent_parameters("water"), ModelKind::RISM3D,
                           DerivativeLevel::Energy, 32};
  request.rism_equation = RismEquation::ReferenceFunctional;
  request.grid_points = std::max<std::size_t>(grid, 4);
  request.max_iterations = max_iterations;
  request.parallel = parallel;
  request.parallel.deterministic = deterministic;
  request.parallel.distributed_fft = !disable_fft;

  SolvationResult result;
  double iteration_sum = 0.0;
  const auto start = std::chrono::steady_clock::now();
  try {
    for (std::size_t repeat = 0; repeat < std::max<std::size_t>(repeats, 1); ++repeat) {
      result = solve(request);
      iteration_sum += static_cast<double>(result.iterations);
    }
  } catch (const std::exception& error) {
    finalize_parallel();
    std::cerr << "solvation solve failed: " << error.what() << '\n';
    return 2;
  }
  const auto stop = std::chrono::steady_clock::now();
  const double seconds = std::chrono::duration<double>(stop - start).count();
  const double cells = static_cast<double>(request.grid_points) * request.grid_points * request.grid_points;
  std::size_t estimated_bytes = 2 * request.grid_points * request.grid_points * request.grid_points * sizeof(double);
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
  // The single-site FFT path keeps six complex 3D buffers in addition to the
  // two density buffers. This is an allocator-independent working-set estimate.
  if (!disable_fft) {
    estimated_bytes += 6 * request.grid_points * request.grid_points * request.grid_points *
                       2 * sizeof(double);
  }
#endif
  std::cout << std::setprecision(12)
            << "backend=" << (deterministic ? "deterministic-reference"
                                             : (force_serial ? "serial" : (kokkos_runtime_initialized() ? "kokkos" : "cpu")))
            << ", deterministic=" << std::boolalpha << deterministic
            << ", equation=ReferenceFunctional"
            << ", repeats=" << std::max<std::size_t>(repeats, 1)
            << ", fft-requested=" << (!disable_fft)
            << ", execution-space=" << (use_kokkos(request.parallel) ? capabilities.execution_space : "Serial")
            << ", memory-space=" << (use_kokkos(request.parallel) ? capabilities.memory_space : "HostSpace")
            << ", host-thread-count=" << capabilities.host_thread_count
            << ", visible-devices=" << capabilities.device_count
            << ", device-id=" << capabilities.device_id
            << ", grid=" << request.grid_points
            << ", iterations=" << result.iterations
            << ", iteration-sum=" << iteration_sum
            << ", converged=" << result.converged
            << ", tolerance=" << request.convergence_threshold
            << ", energy=" << result.energy
            << ", residual=" << result.residual
            << ", estimated-working-set-bytes=" << estimated_bytes
            << ", peak-rss-bytes=" << peak_rss_bytes()
            << ", seconds=" << seconds
            << ", cell-updates-per-second=" << (seconds > 0.0 ? cells * iteration_sum / seconds : 0.0)
            << '\n';
  finalize_parallel();
}
