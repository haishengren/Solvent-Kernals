#include "libsolvent/libsolvent.hpp"
#include "mpi_example_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace {
double component(const libsolvent::Vec3& value, std::size_t axis) {
  return axis == 0 ? value.x : axis == 1 ? value.y : value.z;
}
double& coordinate(libsolvent::Vec3& value, std::size_t axis) {
  return axis == 0 ? value.x : axis == 1 ? value.y : value.z;
}
void require_close(double actual, double expected, double tolerance,
                   const std::string& label) {
  if (!std::isfinite(actual) || !std::isfinite(expected) ||
      std::abs(actual - expected) > tolerance * (1 + std::abs(expected)))
    throw std::runtime_error(label + ": actual=" + std::to_string(actual) +
                             ", expected=" + std::to_string(expected));
}
void require_converged(const libsolvent::SolvationResult& result) {
  if (!result.converged || !std::isfinite(result.residual) || result.residual < 0)
    throw std::runtime_error("a validation solve did not converge");
}
double compare(const libsolvent::SolvationResult& actual,
               const libsolvent::SolvationResult& expected) {
  require_converged(actual);
  require_converged(expected);
  if (actual.gradient.size() != expected.gradient.size() ||
      actual.hessian.size() != expected.hessian.size() ||
      actual.reaction_potential.size() != expected.reaction_potential.size())
    throw std::runtime_error("result shapes differ");
  double maximum = std::abs(actual.energy - expected.energy);
  require_close(actual.energy, expected.energy, 2e-8, "energy backend comparison");
  for (std::size_t atom = 0; atom < actual.gradient.size(); ++atom)
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double a = component(actual.gradient[atom], axis);
      const double b = component(expected.gradient[atom], axis);
      maximum = std::max(maximum, std::abs(a - b));
      require_close(a, b, 2e-7, "gradient backend comparison");
    }
  for (std::size_t entry = 0; entry < actual.hessian.size(); ++entry) {
    maximum = std::max(maximum, std::abs(actual.hessian[entry] - expected.hessian[entry]));
    require_close(actual.hessian[entry], expected.hessian[entry], 2e-5,
                  "Hessian backend comparison");
  }
  for (std::size_t entry = 0; entry < actual.reaction_potential.size(); ++entry) {
    maximum = std::max(maximum, std::abs(actual.reaction_potential[entry] - expected.reaction_potential[entry]));
    require_close(actual.reaction_potential[entry], expected.reaction_potential[entry],
                  2e-8, "reaction potential backend comparison");
  }
  return maximum;
}
double gradient_difference(libsolvent::SolvationRequest request,
                           const libsolvent::SolvationResult& result) {
  request.derivatives = libsolvent::DerivativeLevel::Energy;
  request.reaction_potential_points.clear();
  constexpr double step = 1e-5;
  double maximum = 0.0;
  for (std::size_t atom = 0; atom < request.molecule.atoms.size(); ++atom)
    for (std::size_t axis = 0; axis < 3; ++axis) {
      auto plus = request, minus = request;
      coordinate(plus.molecule.atoms[atom].position, axis) += step;
      coordinate(minus.molecule.atoms[atom].position, axis) -= step;
      const auto p = libsolvent::solve(plus), m = libsolvent::solve(minus);
      require_converged(p); require_converged(m);
      const double numerical = (p.energy - m.energy) / (2 * step);
      const double analytic = component(result.gradient[atom], axis);
      maximum = std::max(maximum, std::abs(analytic - numerical));
      require_close(analytic, numerical, 3e-6, "analytic gradient vs energy difference");
    }
  return maximum;
}
}

// This check exercises standard boundary equations, unlike validation_demo's
// explicit legacy reference functional. All MPI ranks run the same sequence.
int main(int argc, char** argv) {
  using namespace libsolvent;
  ParallelOptions parallel;
  parallel.backend = ParallelBackend::Serial;
  bool mpi = false;
  int rank = 0;
  bool initialized = false;
  try {
    for (int arg = 1; arg < argc; ++arg) {
      const std::string option = argv[arg];
      if (option == "--serial") parallel.backend = ParallelBackend::Serial;
      else if (option == "--kokkos") parallel.backend = ParallelBackend::Kokkos;
      else if (option == "--mpi") { parallel.backend = ParallelBackend::MPI; mpi = true; }
      else if (option == "--threads" && arg + 1 < argc)
        parallel.threads_per_rank = std::stoi(argv[++arg]);
      else throw std::invalid_argument("usage: standard_validation_demo [--serial|--kokkos|--mpi] [--threads N]");
    }
    if (mpi && parallel.backend != ParallelBackend::MPI)
      throw std::invalid_argument("--mpi requires the MPI backend");
#ifdef LIBSOLVENT_HAS_MPI
    if (mpi) {
      if (!libsolvent::examples::initialize_mpi_example(&argc, &argv)) return 2;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      MPI_Comm_size(MPI_COMM_WORLD, &parallel.world_size);
      parallel.rank = rank;
    }
#else
    if (mpi) throw std::invalid_argument("this binary has no MPI support");
#endif
    initialize_parallel(parallel);
    initialized = true;
    const auto capabilities = parallel_capabilities();
    if (rank == 0)
      std::cout << "validation-mode=standard-boundary, world=" << parallel.world_size
                << ", execution-space=" << (use_kokkos(parallel) ? capabilities.execution_space : "Serial")
                << ", host-thread-count=" << capabilities.host_thread_count << '\n';
    SolvationRequest request;
    request.molecule.atoms = {
      {8, -0.834, 1.52, {0.13, -0.11, 0.07}},
      {1, 0.417, 1.20, {0.8872, 0.4760, 0.10}},
      {1, 0.417, 1.20, {-0.6272, 0.4760, -0.03}}};
    request.solvent = solvent_parameters("water");
    request.surface_points_per_atom = 32;
    request.parallel = parallel;
    request.derivatives = DerivativeLevel::Hessian;
    request.continuum_iteration.relative_tolerance = 1e-12;
    request.continuum_iteration.max_iterations = 1000;
    for (const auto& atom : request.molecule.atoms)
      request.reaction_potential_points.push_back(atom.position);
    for (const auto model : {ModelKind::IEFPCM, ModelKind::COSMO, ModelKind::SMD}) {
      request.model = model;
      const auto result = solve(request);
      auto reference = request;
      reference.parallel.backend = ParallelBackend::Serial;
      reference.continuum_solver = ContinuumSolver::DenseCollocation;
      const double backend_error = compare(result, solve(reference));
      const double gradient_error = gradient_difference(request, result);
      double potential_error = 0.0;
      for (std::size_t atom = 0; atom < request.molecule.atoms.size(); ++atom) {
        auto plus = request, minus = request;
        plus.derivatives = minus.derivatives = DerivativeLevel::Energy;
        plus.reaction_potential_points.clear(); minus.reaction_potential_points.clear();
        constexpr double step = 1e-5;
        plus.molecule.atoms[atom].charge += step;
        minus.molecule.atoms[atom].charge -= step;
        const auto p = solve(plus), m = solve(minus);
        require_converged(p); require_converged(m);
        const double numerical = (p.energy - m.energy) / (2 * step);
        potential_error = std::max(potential_error, std::abs(numerical - result.reaction_potential[atom]));
        require_close(result.reaction_potential[atom], numerical, 2e-7,
                      "reaction potential vs charge difference");
      }
      if (rank == 0)
        std::cout << std::setprecision(12) << "model=" << make_model(model)->name()
                  << ", energy=" << result.energy << ", max-backend-error=" << backend_error
                  << ", max-gradient-fd-error=" << gradient_error
                  << ", max-potential-fd-error=" << potential_error << '\n';
    }
    // Dielectric=1 isolates CDS and exercises both generic COT and the
    // published special N-C higher-order/triple branches.
    request.model = ModelKind::SMD;
    request.derivatives = DerivativeLevel::Gradient;
    request.reaction_potential_points.clear();
    request.molecule.atoms = {
      {7, 0, 1.55, {0.0, 0.0, 0.0}}, {6, 0, 1.70, {1.18, 0.02, 0.03}},
      {1, 0, 1.20, {2.20, 0.21, 0.11}}, {8, 0, 1.52, {1.40, 1.20, -0.17}}};
    for (const std::string solvent : {"water", "acetonitrile"}) {
      request.solvent = solvent_parameters(solvent);
      request.solvent.dielectric = 1.0;
      const auto result = solve(request);
      const double error = gradient_difference(request, result);
      if (rank == 0)
        std::cout << "component=CDS, solvent=" << solvent << ", energy=" << result.energy
                  << ", max-gradient-fd-error=" << error << '\n';
    }
    if (rank == 0) std::cout << "standard continuum validation passed\n";
    finalize_parallel();
#ifdef LIBSOLVENT_HAS_MPI
    if (mpi) MPI_Finalize();
#endif
    return 0;
  } catch (const std::exception& error) {
    if (rank == 0) std::cerr << "standard continuum validation failed: " << error.what() << '\n';
    if (initialized) finalize_parallel();
#ifdef LIBSOLVENT_HAS_MPI
    int active = 0, finalized = 0;
    MPI_Initialized(&active); MPI_Finalized(&finalized);
    if (active && !finalized) MPI_Abort(MPI_COMM_WORLD, 2);
#endif
    return 2;
  }
}
