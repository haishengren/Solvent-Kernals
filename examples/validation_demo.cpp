#include "libsolvent/libsolvent.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

double component(const libsolvent::Vec3& value, int axis) {
  return axis == 0 ? value.x : axis == 1 ? value.y : value.z;
}

const char* model_name(libsolvent::ModelKind model) {
  switch (model) {
    case libsolvent::ModelKind::IEFPCM: return "IEFPCM";
    case libsolvent::ModelKind::COSMO: return "COSMO";
    case libsolvent::ModelKind::SMD: return "SMD";
    case libsolvent::ModelKind::RISM3D: return "RISM3D";
  }
  return "unknown";
}

double validate_model(libsolvent::ModelKind model, bool serial,
                      std::size_t grid_points, std::size_t surface_points,
                      libsolvent::RismClosure closure = libsolvent::RismClosure::KH) {
  using namespace libsolvent;
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  SolvationRequest request{water, solvent_parameters("water"), model,
                           DerivativeLevel::Gradient, surface_points};
  request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  request.rism_equation = RismEquation::ReferenceFunctional;
  request.grid_points = grid_points;
  request.max_iterations = 400;
  request.convergence_threshold = 1e-8;
  request.rism_closure = closure;
  if (serial) request.parallel.backend = ParallelBackend::Serial;

  const auto result = solve(request);
  constexpr double step = 2e-4;
  double max_error = 0.0;
  for (std::size_t atom = 0; atom < water.atoms.size(); ++atom) {
    for (int axis = 0; axis < 3; ++axis) {
      auto plus = request;
      auto minus = request;
      plus.derivatives = DerivativeLevel::Energy;
      minus.derivatives = DerivativeLevel::Energy;
      auto& plus_position = plus.molecule.atoms[atom].position;
      auto& minus_position = minus.molecule.atoms[atom].position;
      if (axis == 0) {
        plus_position.x += step;
        minus_position.x -= step;
      } else if (axis == 1) {
        plus_position.y += step;
        minus_position.y -= step;
      } else {
        plus_position.z += step;
        minus_position.z -= step;
      }
      const double finite_difference =
          (solve(plus).energy - solve(minus).energy) / (2.0 * step);
      max_error = std::max(max_error,
                           std::abs(finite_difference - component(result.gradient[atom], axis)));
    }
  }
  const char* closure_name = closure == RismClosure::HNC ? "-HNC" : "-KH";
  std::cout << std::setprecision(12) << model_name(model)
            << (model == ModelKind::RISM3D ? closure_name : "")
            << " energy=" << result.energy
            << " max-gradient-error=" << max_error
            << " iterations=" << result.iterations
            << " residual=" << result.residual
            << " converged=" << std::boolalpha << result.converged << '\n';
  return max_error;
}

double validate_smd_connectivity(bool nonbonded_nc) {
  using namespace libsolvent;
  Molecule molecule{
      {{7, -0.3, 1.5, {0.0, 0.0, 0.0}},
       {6, 0.5, 1.7, {1.3, 0.0, 0.0}},
       {8, -0.5, 1.52, {2.45, 0.0, 0.0}},
       {1, 0.3, 1.2, {-0.5, 0.8, 0.0}}},
      nonbonded_nc ? std::vector<Bond>{{1, 2, 2}, {0, 3, 1}}
                   : std::vector<Bond>{{0, 1, 1}, {1, 2, 2}, {0, 3, 1}}};
  SolvationRequest request{molecule, solvent_parameters("water"), ModelKind::SMD,
                           DerivativeLevel::Gradient, 48};
  request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  request.rism_equation = RismEquation::ReferenceFunctional;
  const auto result = solve(request);
  constexpr double step = 1e-4;
  auto plus = request;
  auto minus = request;
  plus.derivatives = DerivativeLevel::Energy;
  minus.derivatives = DerivativeLevel::Energy;
  plus.molecule.atoms[0].position.x += step;
  minus.molecule.atoms[0].position.x -= step;
  const double finite_difference =
      (solve(plus).energy - solve(minus).energy) / (2.0 * step);
  const double error = std::abs(finite_difference - result.gradient[0].x);
  std::cout << std::setprecision(12)
            << (nonbonded_nc ? "SMD-nonbonded-NC" : "SMD-bonded-NC")
            << " max-gradient-error=" << error << '\n';
  return error;
}

double validate_coupled_rism(bool serial) {
  using namespace libsolvent;
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  auto solvent = solvent_parameters("water");
  solvent.rism_sites = {{"oxygen", -0.834, 0.5, 1.5},
                        {"hydrogen", 0.417, 1.0, 1.5}};
  solvent.rism_direct_correlation = {0.14, 0.03, 0.02, 0.12};
  SolvationRequest request{water, solvent, ModelKind::RISM3D,
                           DerivativeLevel::Gradient, 16};
  request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  request.rism_equation = RismEquation::ReferenceFunctional;
  request.grid_points = 10;
  request.max_iterations = 300;
  request.convergence_threshold = 1e-8;
  if (serial) request.parallel.backend = ParallelBackend::Serial;
  const auto result = solve(request);
  constexpr double step = 2e-4;
  auto plus = request;
  auto minus = request;
  plus.derivatives = DerivativeLevel::Energy;
  minus.derivatives = DerivativeLevel::Energy;
  plus.molecule.atoms[0].position.x += step;
  minus.molecule.atoms[0].position.x -= step;
  const double finite_difference =
      (solve(plus).energy - solve(minus).energy) / (2.0 * step);
  const double error = std::abs(finite_difference - result.gradient[0].x);
  auto stencil_request = request;
  stencil_request.derivatives = DerivativeLevel::Energy;
  stencil_request.parallel.distributed_fft = false;
  const double stencil_energy = solve(stencil_request).energy;
  const double backend_difference = std::abs(result.energy - stencil_energy);
  std::cout << std::setprecision(12)
            << "RISM3D-coupled energy=" << result.energy
            << " max-gradient-error=" << error
            << " fft-stencil-energy-difference=" << backend_difference << '\n';
  return std::max(error, backend_difference);
}

double validate_multisite_convolution_kernels(bool serial) {
  using namespace libsolvent;
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  auto coupled_solvent = solvent_parameters("water");
  coupled_solvent.rism_sites = {{"oxygen", -0.834, 0.5, 1.5},
                                {"hydrogen", 0.417, 1.0, 1.5}};
  coupled_solvent.rism_direct_correlation = {0.14, 0.03, 0.02, 0.12};
  SolvationRequest reference{water, coupled_solvent, ModelKind::RISM3D,
                             DerivativeLevel::Energy, 16};
  reference.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  reference.rism_equation = RismEquation::ReferenceFunctional;
  reference.grid_points = 10;
  reference.max_iterations = 300;
  reference.convergence_threshold = 1e-8;
  if (serial) reference.parallel.backend = ParallelBackend::Serial;

  auto kernel_solvent = coupled_solvent;
  kernel_solvent.rism_direct_correlation.clear();
  const std::size_t site_count = kernel_solvent.rism_sites.size();
  const std::size_t n = reference.grid_points;
  const std::size_t total = n * n * n;
  kernel_solvent.rism_site_convolution_kernels.assign(site_count * site_count * total, 0.0);
  const auto index = [n](std::size_t x, std::size_t y, std::size_t z) {
    return (z * n + y) * n + x;
  };
  const double coefficients[] = {0.14, 0.03, 0.02, 0.12};
  for (std::size_t target = 0; target < site_count; ++target) {
    for (std::size_t source = 0; source < site_count; ++source) {
      const std::size_t offset = (target * site_count + source) * total;
      const double coefficient = coefficients[target * site_count + source];
      kernel_solvent.rism_site_convolution_kernels[offset + index(1, 0, 0)] = coefficient;
      kernel_solvent.rism_site_convolution_kernels[offset + index(n - 1, 0, 0)] = coefficient;
      kernel_solvent.rism_site_convolution_kernels[offset + index(0, 1, 0)] = coefficient;
      kernel_solvent.rism_site_convolution_kernels[offset + index(0, n - 1, 0)] = coefficient;
      kernel_solvent.rism_site_convolution_kernels[offset + index(0, 0, 1)] = coefficient;
      kernel_solvent.rism_site_convolution_kernels[offset + index(0, 0, n - 1)] = coefficient;
    }
  }
  auto custom = reference;
  custom.solvent = kernel_solvent;
  const double reference_energy = solve(reference).energy;
  const double custom_energy = solve(custom).energy;
  const double error = std::abs(reference_energy - custom_energy);
  auto custom_gradient_request = custom;
  custom_gradient_request.derivatives = DerivativeLevel::Gradient;
  const auto custom_gradient = solve(custom_gradient_request).gradient;
  constexpr double step = 2e-4;
  auto plus = custom;
  auto minus = custom;
  plus.molecule.atoms[0].position.x += step;
  minus.molecule.atoms[0].position.x -= step;
  const double finite_difference = (solve(plus).energy - solve(minus).energy) / (2.0 * step);
  const double gradient_error = std::abs(finite_difference - custom_gradient[0].x);
  std::cout << std::setprecision(12)
            << "RISM3D-multisite-kernel energy=" << custom_energy
            << " reference-energy=" << reference_energy
            << " energy-difference=" << error
            << " max-gradient-error=" << gradient_error << '\n';
  return std::max(error, gradient_error);
}

double validate_rism_convolution_kernel(bool serial, std::size_t grid_points) {
  using namespace libsolvent;
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  SolvationRequest reference{water, solvent_parameters("water"), ModelKind::RISM3D,
                             DerivativeLevel::Energy, 16};
  reference.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  reference.rism_equation = RismEquation::ReferenceFunctional;
  reference.grid_points = std::max<std::size_t>(grid_points, 4);
  reference.max_iterations = 300;
  reference.convergence_threshold = 1e-8;
  if (serial) reference.parallel.backend = ParallelBackend::Serial;

  const std::size_t n = reference.grid_points;
  const double h = std::max(reference.grid_spacing, 1e-3);
  const double length = std::max(reference.rism_correlation_length, h);
  const double weight = std::exp(-(h * h) / (2.0 * length * length)) / 6.0;
  auto custom = reference;
  custom.solvent.rism_convolution_kernel.assign(n * n * n, 0.0);
  const auto index = [n](std::size_t x, std::size_t y, std::size_t z) {
    return (z * n + y) * n + x;
  };
  custom.solvent.rism_convolution_kernel[index(1, 0, 0)] = weight;
  custom.solvent.rism_convolution_kernel[index(n - 1, 0, 0)] = weight;
  custom.solvent.rism_convolution_kernel[index(0, 1, 0)] = weight;
  custom.solvent.rism_convolution_kernel[index(0, n - 1, 0)] = weight;
  custom.solvent.rism_convolution_kernel[index(0, 0, 1)] = weight;
  custom.solvent.rism_convolution_kernel[index(0, 0, n - 1)] = weight;

  const double reference_energy = solve(reference).energy;
  const double custom_energy = solve(custom).energy;
  const double error = std::abs(reference_energy - custom_energy);
  auto asymmetric = custom;
  asymmetric.solvent.rism_convolution_kernel.assign(n * n * n, 0.0);
  asymmetric.solvent.rism_convolution_kernel[index(2, 1, 0)] = 0.18;
  auto asymmetric_serial = asymmetric;
  asymmetric_serial.parallel.backend = ParallelBackend::Serial;
  const double asymmetric_backend_difference =
      std::abs(solve(asymmetric_serial).energy - solve(asymmetric).energy);
  std::cout << std::setprecision(12)
            << "RISM3D-custom-kernel energy=" << custom_energy
            << " reference-energy=" << reference_energy
            << " energy-difference=" << error
            << " asymmetric-backend-difference=" << asymmetric_backend_difference << '\n';
  return std::max(error, asymmetric_backend_difference);
}

double validate_density_cavity(bool serial) {
  using namespace libsolvent;
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  SolvationRequest request{water, solvent_parameters("water"), ModelKind::IEFPCM,
                           DerivativeLevel::Gradient, 32};
  request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  request.rism_equation = RismEquation::ReferenceFunctional;
  request.electron_density = {
      {{2.92, 0.0, 0.0}, 0.004, 0.5},
      {{-2.92, 0.0, 0.0}, 0.004, 0.5},
      {{0.0, 2.92, 0.0}, 0.004, 0.5}};
  request.use_density_cavity = true;
  request.cavity_density_threshold = 1e-3;
  request.cavity_density_width = 2e-4;
  if (serial) request.parallel.backend = ParallelBackend::Serial;
  const auto result = solve(request);
  constexpr double step = 2e-4;
  auto plus = request;
  auto minus = request;
  plus.derivatives = DerivativeLevel::Energy;
  minus.derivatives = DerivativeLevel::Energy;
  plus.molecule.atoms[0].position.x += step;
  minus.molecule.atoms[0].position.x -= step;
  const double finite_difference =
      (solve(plus).energy - solve(minus).energy) / (2.0 * step);
  const double error = std::abs(finite_difference - result.gradient[0].x);
  std::cout << std::setprecision(12)
            << "IEFPCM-density-cavity energy=" << result.energy
            << " max-gradient-error=" << error << '\n';
  return error;
}

double validate_density_isosurface(bool serial) {
  using namespace libsolvent;
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  SolvationRequest request{water, solvent_parameters("water"), ModelKind::IEFPCM,
                           DerivativeLevel::Gradient, 24};
  request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  request.rism_equation = RismEquation::ReferenceFunctional;
  request.electron_density = {
      {{0.0000, 0.0000, 0.0000}, 8.0, 1.0},
      {{0.7572, 0.5860, 0.0000}, 1.0, 1.0},
      {{-0.7572, 0.5860, 0.0000}, 1.0, 1.0}};
  request.use_density_isosurface = true;
  request.cavity_density_threshold = 1e-2;
  request.cavity_density_width = 2e-4;
  request.density_isosurface_samples = 24;
  if (serial) request.parallel.backend = ParallelBackend::Serial;
  const auto result = solve(request);
  constexpr double step = 2e-4;
  auto plus = request;
  auto minus = request;
  plus.derivatives = DerivativeLevel::Energy;
  minus.derivatives = DerivativeLevel::Energy;
  plus.molecule.atoms[0].position.x += step;
  minus.molecule.atoms[0].position.x -= step;
  const double finite_difference =
      (solve(plus).energy - solve(minus).energy) / (2.0 * step);
  const double error = std::abs(finite_difference - result.gradient[0].x);
  std::cout << std::setprecision(12)
            << "IEFPCM-density-isosurface energy=" << result.energy
            << " max-gradient-error=" << error << '\n';
  return error;
}

double validate_born_sphere(bool serial) {
  using namespace libsolvent;
  Molecule ion{{{1, 1.0, 1.5, {0.0, 0.0, 0.0}}}};
  SolvationRequest request{ion, solvent_parameters("water"), ModelKind::IEFPCM,
                           DerivativeLevel::Energy, 64};
  request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  request.rism_equation = RismEquation::ReferenceFunctional;
  if (serial) request.parallel.backend = ParallelBackend::Serial;
  const double result = solve(request).energy;
  const double radius = ion.atoms.front().radius + request.solvent.probe_radius;
  const double dielectric = request.solvent.dielectric;
  constexpr double coulomb_prefactor = 14.3996454784255;
  const double expected = -0.5 * coulomb_prefactor *
                          (1.0 - 1.0 / dielectric) / radius;
  const double error = std::abs(result - expected);
  std::cout << std::setprecision(12)
            << "IEFPCM-born-sphere energy=" << result
            << " analytic=" << expected
            << " abs-error=" << error << '\n';
  return error;
}

double validate_hessian(libsolvent::ModelKind model, bool serial,
                        std::size_t grid_points, std::size_t surface_points) {
  using namespace libsolvent;
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  SolvationRequest request{water, solvent_parameters("water"), model,
                           DerivativeLevel::Hessian, surface_points};
  request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  request.rism_equation = RismEquation::ReferenceFunctional;
  request.grid_points = grid_points;
  request.max_iterations = 400;
  if (serial) request.parallel.backend = ParallelBackend::Serial;
  const auto result = solve(request);
  if ((model == ModelKind::IEFPCM || model == ModelKind::COSMO) &&
      result.hessian_source != HessianSource::CentralDifferenceReference)
    throw std::runtime_error(
        "overlapping continuum spheres did not use the Hessian reference path");
  const std::size_t degrees = water.atoms.size() * 3;
  double asymmetry = 0.0;
  double step_consistency = 0.0;
  if (result.hessian.size() == degrees * degrees) {
    for (std::size_t row = 0; row < degrees; ++row) {
      for (std::size_t column = 0; column < degrees; ++column) {
        asymmetry = std::max(asymmetry,
                             std::abs(result.hessian[row * degrees + column] -
                                      result.hessian[column * degrees + row]));
      }
    }
    // The production Hessian uses the library's reference displacement.  A
    // second, independent displacement gives a local step-size consistency
    // check instead of treating symmetry alone as numerical validation.
    const auto independent = finite_difference_hessian_reference(request, 3.0e-4);
    for (std::size_t index = 0; index < independent.size(); ++index) {
      step_consistency = std::max(
          step_consistency, std::abs(result.hessian[index] - independent[index]));
    }
  } else {
    asymmetry = 1.0;
    step_consistency = 1.0;
  }
  std::cout << std::setprecision(12) << model_name(model)
            << " hessian-elements=" << result.hessian.size()
            << " max-hessian-asymmetry=" << asymmetry
            << " max-hessian-step-difference=" << step_consistency << '\n';
  return std::max(asymmetry, step_consistency);
}

double validate_analytic_surface_hessian(bool serial) {
  using namespace libsolvent;
  // Keep all expanded atomic spheres disjoint so the exposed tessellation is
  // a fixed local-frame quadrature under an infinitesimal displacement.  This
  // exercises the closed-form Phi^2 Hessian, while the independent reference
  // remains the production central-difference interface.
  Molecule separated{{{1, 1.0, 1.5, {0.0, 0.0, 0.0}},
                      {8, -0.6, 1.52, {8.0, 0.2, -0.3}},
                      {1, -0.4, 1.2, {-8.0, 0.4, 0.5}}}};
  double maximum_error = 0.0;
  for (const auto model : {ModelKind::IEFPCM, ModelKind::COSMO}) {
    SolvationRequest request{separated, solvent_parameters("water"), model,
                             DerivativeLevel::Hessian, 16};
    request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
    if (serial) request.parallel.backend = ParallelBackend::Serial;
    const auto actual = solve(request);
    if (actual.hessian_source != HessianSource::AnalyticSurfaceApproximation)
      throw std::runtime_error("disjoint continuum Hessian did not use analytic source");
    const auto reference = finite_difference_hessian_reference(request, 3.0e-4);
    if (actual.hessian.size() != reference.size())
      throw std::runtime_error("analytic continuum Hessian size differs from reference");
    double error = 0.0;
    for (std::size_t index = 0; index < reference.size(); ++index)
      error = std::max(error, std::abs(actual.hessian[index] - reference[index]));
    maximum_error = std::max(maximum_error, error);
    if (error > 2.0e-7)
      throw std::runtime_error("analytic continuum Hessian differs from central difference");
    // An independent energy-only curvature check guards against accidentally
    // differentiating an already differentiated gradient in the regression
    // baseline.  The diagonal is enough to exercise the second kernel while
    // keeping the validation cost bounded.
    auto energy_request = request;
    energy_request.derivatives = DerivativeLevel::Energy;
    const double base_energy = solve(energy_request).energy;
    constexpr double energy_step = 3.0e-4;
    const std::size_t degrees = separated.atoms.size() * 3;
    double energy_error = 0.0;
    for (std::size_t degree = 0; degree < degrees; ++degree) {
      const std::size_t atom = degree / 3;
      const std::size_t axis = degree % 3;
      auto plus = energy_request;
      auto minus = energy_request;
      auto coordinate = [axis](Vec3& position) -> double& {
        return axis == 0 ? position.x : axis == 1 ? position.y : position.z;
      };
      coordinate(plus.molecule.atoms[atom].position) += energy_step;
      coordinate(minus.molecule.atoms[atom].position) -= energy_step;
      const double numerical = (solve(plus).energy - 2.0 * base_energy +
                                solve(minus).energy) /
                               (energy_step * energy_step);
      const double diagonal = actual.hessian[degree * degrees + degree];
      energy_error = std::max(energy_error, std::abs(numerical - diagonal));
    }
    maximum_error = std::max(maximum_error, energy_error);
    if (energy_error > 3.0e-6)
      throw std::runtime_error("analytic continuum Hessian differs from energy curvature");
    std::cout << std::setprecision(12)
              << "analytic-surface-hessian=" << model_name(model)
              << " max-reference-error=" << error
              << " max-energy-diagonal-error=" << energy_error << '\n';
  }
  return maximum_error;
}

} // namespace

int main(int argc, char** argv) {
  using namespace libsolvent;
  bool serial = false;
  bool hessian = false;
  std::size_t grid_points = 12;
  std::size_t surface_points = 24;
  for (int index = 1; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "--serial") {
      serial = true;
    } else if (option == "--hessian") {
      hessian = true;
    } else if (option == "--grid" && index + 1 < argc) {
      grid_points = static_cast<std::size_t>(std::stoul(argv[++index]));
    } else if (option == "--surface" && index + 1 < argc) {
      surface_points = static_cast<std::size_t>(std::stoul(argv[++index]));
    } else {
      std::cerr << "usage: " << argv[0]
                << " [--serial] [--hessian] [--grid N] [--surface N]\n";
      return 2;
    }
  }

  initialize_parallel();
  std::cout << "validation-mode=legacy-reference, continuum-solver=SurfaceChargeApproximation, "
               "rism-equation=ReferenceFunctional\n";
  double maximum_error = 0.0;
  maximum_error = std::max(maximum_error,
                           validate_model(ModelKind::IEFPCM, serial, grid_points, surface_points));
  maximum_error = std::max(maximum_error,
                           validate_model(ModelKind::COSMO, serial, grid_points, surface_points));
  maximum_error = std::max(maximum_error,
                           validate_model(ModelKind::SMD, serial, grid_points, surface_points));
  maximum_error = std::max(maximum_error, validate_smd_connectivity(false));
  maximum_error = std::max(maximum_error, validate_smd_connectivity(true));
  maximum_error = std::max(maximum_error, validate_density_cavity(serial));
  maximum_error = std::max(maximum_error, validate_density_isosurface(serial));
  maximum_error = std::max(maximum_error, validate_born_sphere(serial));
  maximum_error = std::max(maximum_error, validate_coupled_rism(serial));
  maximum_error = std::max(maximum_error,
                           validate_multisite_convolution_kernels(serial));
  maximum_error = std::max(maximum_error,
                           validate_rism_convolution_kernel(serial, grid_points));
  maximum_error = std::max(maximum_error,
                           validate_model(ModelKind::RISM3D, serial, grid_points, surface_points));
  maximum_error = std::max(maximum_error,
                           validate_model(ModelKind::RISM3D, serial, grid_points, surface_points,
                                          RismClosure::HNC));
  if (hessian) {
    maximum_error = std::max(maximum_error,
                             validate_analytic_surface_hessian(serial));
    maximum_error = std::max(maximum_error,
                             validate_hessian(ModelKind::IEFPCM, serial, grid_points, surface_points));
    maximum_error = std::max(maximum_error,
                             validate_hessian(ModelKind::COSMO, serial, grid_points, surface_points));
    maximum_error = std::max(maximum_error,
                             validate_hessian(ModelKind::SMD, serial, grid_points, surface_points));
    maximum_error = std::max(maximum_error,
                             validate_hessian(ModelKind::RISM3D, serial, grid_points, surface_points));
  }
  finalize_parallel();
  return maximum_error <= 2e-4 ? 0 : 1;
}
