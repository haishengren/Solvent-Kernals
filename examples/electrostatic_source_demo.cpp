#include "libsolvent/libsolvent.hpp"
#include <iomanip>
#include <iostream>

int main() {
  using namespace libsolvent;
  initialize_parallel();
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  SolvationRequest request{water, solvent_parameters("water"), ModelKind::IEFPCM,
                           DerivativeLevel::Energy, 32};
  const auto atom_charge_result = solve(request);
  request.continuum_solver = ContinuumSolver::DenseCollocation;
  const auto dense_atom_charge_result = solve(request);

  // A quantum-chemistry adapter can replace atom charges with fitted ESP or
  // density-quadrature charges without changing the model interface.
  request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  request.electrostatic_sources = {
      {{0.0000, 0.0000, 0.0000}, -0.70},
      {{0.7572, 0.5860, 0.0000}, 0.35},
      {{-0.7572, 0.5860, 0.0000}, 0.35}};
  const auto fitted_charge_result = solve(request);
  request.continuum_solver = ContinuumSolver::DenseCollocation;
  const auto dense_fitted_charge_result = solve(request);

  // A density provider can pass positive electron number density and a
  // quadrature volume. This minimal point quadrature puts the electrons on
  // the nuclei only to exercise the adapter; production drivers should pass
  // their full atom-centred or real-space quadrature grid.
  request.electrostatic_sources.clear();
  request.electron_density = {
      {{0.0000, 0.0000, 0.0000}, 8.0, 1.0},
      {{0.7572, 0.5860, 0.0000}, 1.0, 1.0},
      {{-0.7572, 0.5860, 0.0000}, 1.0, 1.0}};
  request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  const auto density_result = solve(request);
  request.use_density_cavity = true;
  request.cavity_density_threshold = 1.0e-3;
  request.cavity_density_width = 2.0e-4;
  const auto density_cavity_result = solve(request);
  request.use_density_isosurface = true;
  request.cavity_density_threshold = 1.0e-2;
  request.density_isosurface_samples = 32;
  const auto density_isosurface_result = solve(request);
  std::cout << std::setprecision(12)
            << "atom-charge energy = " << atom_charge_result.energy << '\n'
            << "dense atom-charge energy = " << dense_atom_charge_result.energy << '\n'
            << "auxiliary-source energy = " << fitted_charge_result.energy << '\n'
            << "dense auxiliary-source energy = " << dense_fitted_charge_result.energy << '\n'
            << "electron-density energy = " << density_result.energy << '\n'
            << "electron-density cavity energy = " << density_cavity_result.energy << '\n'
            << "electron-density isosurface energy = " << density_isosurface_result.energy << '\n';
  finalize_parallel();
}
