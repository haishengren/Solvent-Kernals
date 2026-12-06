#include <SolventKernals/SolventKernals.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard runtime(argc, argv);  // Owned by the host program.
  namespace sk = SolventKernals;
  sk::SolvationRequest request;
  request.molecule.atoms = {{1, 1.0, 1.1, {0.0, 0.0, 0.0}},
                            {2, 2.0, 1.4, {3.0, 0.0, 0.0}}};
  request.solvent = sk::solvent_parameters("water");
  request.model = sk::ModelKind::IEFPCM;
  request.derivatives = sk::DerivativeLevel::Gradient;
  request.continuum_cavity = sk::ContinuumCavity::SWIG;
  request.continuum_solver = sk::ContinuumSolver::MatrixFree;
  request.swig.lebedev_points = 302;
  const auto result = sk::evaluate(request);

  // PySCF 2.14.0, nuclear sources only. Gradient values use the precision
  // printed in the archived independent comparison.
  constexpr double reference_energy = -20.169598582138939;  // eV
  constexpr std::array<double, 6> reference_gradient = {
      -0.869109478, 0.0, 0.0, 0.869109478, 0.0, 0.0};      // eV/angstrom
  if (!result.converged || result.gradient.size() != 2) return 1;
  const double energy_error = std::abs(result.energy - reference_energy);
  double gradient_error = 0.0;
  for (std::size_t i = 0; i < result.gradient.size(); ++i) {
    const auto &g = result.gradient[i];
    const std::array<double,3> v{g.x, g.y, g.z};
    for (std::size_t j = 0; j < v.size(); ++j) {
      if (!std::isfinite(v[j])) return 1;
      gradient_error = std::max(gradient_error, std::abs(v[j] - reference_gradient[3*i+j]));
    }
  }
  std::cout << std::setprecision(12) << "energy_eV=" << result.energy
            << " abs_energy_error_eV=" << energy_error
            << " max_gradient_error_eV_per_angstrom=" << gradient_error << '\n';
  return energy_error <= 1e-7 && gradient_error <= 1e-6 ? 0 : 1;
}
