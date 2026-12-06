#include "libsolvent/libsolvent.hpp"

#include <iomanip>
#include <iostream>

int main() {
  using namespace libsolvent;
  constexpr double kcal_to_ev = 0.0433641042418;
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  constexpr std::size_t surface_points = 5000;
  auto solvent = solvent_parameters("water");
  std::cout << "smd-database-records=" << smd_database_record_count()
            << ", smd-database-source-sha256="
            << smd_database_source_sha256() << '\n';
  SolvationRequest smd_request{water, solvent, ModelKind::SMD,
                               DerivativeLevel::Energy, surface_points};
  // This fixture compares only CDS with the external Fortran implementation.
  // Identical electrostatics cancel below; retain the inexpensive reference
  // solver explicitly instead of timing the large boundary systems here.
  smd_request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  smd_request.parallel.backend = ParallelBackend::Serial;
  std::cout << "crosscheck-component=CDS, electrostatic-solver=SurfaceChargeApproximation\n";
  const auto smd = solve(smd_request);

  auto pcm_request = smd_request;
  pcm_request.model = ModelKind::IEFPCM;
  // Subtract electrostatics on exactly the same intrinsic SMD cavity.
  pcm_request.solvent.probe_radius = 0.0;
  for (auto& atom : pcm_request.molecule.atoms)
    atom.radius = smd_intrinsic_coulomb_radius(atom.atomic_number, solvent.smd_hbond_acidity);
  const auto pcm = solve(pcm_request);
  std::vector<double> cds_radii;
  for (const auto& atom : water.atoms)
    cds_radii.push_back(smd_vdw_radius(atom.atomic_number));
  const double exposed_area = weighted_sasa(water, cds_radii,
      solvent.smd_probe_radius).weighted_area;
  std::cout << std::setprecision(12)
            << "cpp-smd-cds-kcal-mol="
            << (smd.energy - pcm.energy) / kcal_to_ev << '\n'
            << "cpp-smd-exposed-area-A2=" << exposed_area << '\n';

  auto methanol = solvent_parameters("methanol");
  SolvationRequest methanol_request{water, methanol, ModelKind::SMD,
                                    DerivativeLevel::Energy, surface_points};
  methanol_request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  methanol_request.parallel.backend = ParallelBackend::Serial;
  const auto methanol_smd = solve(methanol_request);
  auto methanol_pcm_request = methanol_request;
  methanol_pcm_request.model = ModelKind::IEFPCM;
  methanol_pcm_request.solvent.probe_radius = 0.0;
  for (auto& atom : methanol_pcm_request.molecule.atoms)
    atom.radius = smd_intrinsic_coulomb_radius(atom.atomic_number, methanol.smd_hbond_acidity);
  const auto methanol_pcm = solve(methanol_pcm_request);
  std::cout << "cpp-methanol-smd-cds-kcal-mol="
            << (methanol_smd.energy - methanol_pcm.energy) / kcal_to_ev << '\n';
  return 0;
}
