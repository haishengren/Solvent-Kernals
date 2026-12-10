#include "libsolvent/libsolvent.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  using namespace libsolvent;
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  auto solvent = solvent_parameters("water");
  solvent.rism_sites = {
      {"oxygen", -0.834, 0.5, 1.5},
      {"hydrogen", 0.417, 1.0, 1.5}};
  SolvationRequest request{water, solvent, ModelKind::RISM3D, DerivativeLevel::Energy, 16};
  request.rism_equation = RismEquation::ReferenceFunctional;
  request.grid_points = 12;
  request.max_iterations = 400;
  bool pair_kernel = false;
  std::string pair_kernel_file;
  for (int arg = 1; arg < argc; ++arg) {
    if (std::string(argv[arg]) == "--serial") request.parallel.backend = ParallelBackend::Serial;
    if (std::string(argv[arg]) == "--gradient") request.derivatives = DerivativeLevel::Gradient;
    if (std::string(argv[arg]) == "--stencil") request.parallel.distributed_fft = false;
    if (std::string(argv[arg]) == "--coupled")
      request.solvent.rism_direct_correlation = {0.14, 0.03, 0.02, 0.12};
    if (std::string(argv[arg]) == "--pair-kernel") pair_kernel = true;
    if (std::string(argv[arg]) == "--pair-kernel-file" && arg + 1 < argc)
      pair_kernel_file = argv[++arg];
  }
  if (pair_kernel) {
    request.solvent.rism_direct_correlation.clear();
    const std::size_t n = request.grid_points;
    const std::size_t total = n * n * n;
    request.solvent.rism_site_convolution_kernels.assign(4 * total, 0.0);
    const auto index = [n](std::size_t x, std::size_t y, std::size_t z) {
      return (z * n + y) * n + x;
    };
    const double coefficients[] = {0.14, 0.03, 0.02, 0.12};
    for (std::size_t target = 0; target < 2; ++target) {
      for (std::size_t source = 0; source < 2; ++source) {
        const std::size_t offset = (target * 2 + source) * total;
        const double coefficient = coefficients[target * 2 + source];
        request.solvent.rism_site_convolution_kernels[offset + index(1, 0, 0)] = coefficient;
        request.solvent.rism_site_convolution_kernels[offset + index(n - 1, 0, 0)] = coefficient;
        request.solvent.rism_site_convolution_kernels[offset + index(0, 1, 0)] = coefficient;
        request.solvent.rism_site_convolution_kernels[offset + index(0, n - 1, 0)] = coefficient;
        request.solvent.rism_site_convolution_kernels[offset + index(0, 0, 1)] = coefficient;
        request.solvent.rism_site_convolution_kernels[offset + index(0, 0, n - 1)] = coefficient;
      }
    }
  }
  if (!pair_kernel_file.empty()) {
    request.solvent.rism_direct_correlation.clear();
    request.solvent.rism_site_convolution_kernels =
        load_rism_site_convolution_kernels(
            pair_kernel_file, request.solvent.rism_sites.size(),
            request.grid_points);
    pair_kernel = true;
  }
  initialize_parallel(request.parallel);
  const auto start = std::chrono::steady_clock::now();
  const auto result = solve(request);
  double gradient_norm = 0.0;
  for (const auto& value : result.gradient) gradient_norm += dot(value, value);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::cout << std::setprecision(12)
            << "equation=ReferenceFunctional, sites=" << result.density_site_count
            << ", backend=" << (use_kokkos(request.parallel) ? "kokkos" : "serial")
            << ", pair-kernel=" << std::boolalpha << pair_kernel
            << ", density-values=" << result.solvent_density.size()
            << ", energy=" << result.energy
            << ", residual=" << result.residual
            << ", |g|=" << std::sqrt(gradient_norm)
            << ", converged=" << std::boolalpha << result.converged
            << ", seconds=" << seconds
            << ", cell-updates-per-second="
            << (seconds > 0.0 ? static_cast<double>(result.density_site_count) * request.grid_points *
                                   request.grid_points * request.grid_points * result.iterations / seconds
                               : 0.0)
            << '\n';
  finalize_parallel();
}
