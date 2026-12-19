#include <Kokkos_Core.hpp>
#include <SolventKernals/SolventKernals.hpp>
#include <cmath>
#include <numeric>
#include <stdexcept>

using namespace libsolvent;
namespace {
void check(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

SolvationRequest fixture() {
  SolvationRequest q;
  q.model = ModelKind::RISM3D;
  q.grid_points = 7;
  q.grid_spacing = .9;
  q.rism_grid_center = {.3, -.2, .25};
  q.molecule.atoms = {{1, .003, 1., {-.42, .18, -.13}, .75, .00035},
                      {1, -.003, 1., {.63, -.27, .41}, .68, .00022}};
  q.solvent.rism_sites = {{"A", .12, .025, 1, .83, .00025},
                          {"B", -.12, .05, 1, .77, .00031}};
  auto &r = q.solvent.rism_radial_susceptibility;
  r = {1., 16, std::vector<double>(64)};
  for (std::size_t i = 0; i < 16; ++i)
    r.values[i] = r.values[48 + i] = 1.;
  q.parallel.backend = ParallelBackend::Kokkos;
  q.rism_mixing = 1;
  q.rism_iteration.acceleration = RismAcceleration::DIIS;
  q.rism_iteration.stationary_energy = true;
  q.convergence_threshold = 1e-11;
  return q;
}

void compare(const SolvationRequest &q, bool identity) {
  auto fine = q;
  fine.grid_points *= 2;
  fine.grid_spacing /= 2;
  auto full = SolventKernals::evaluate(fine);
  check(full.converged, "fine reference");
  const auto &c = full.rism_direct_correlation;
  double moment = 0;
  for (std::size_t i = 0; i < c.size(); ++i)
    moment += c[i] * q.solvent.rism_sites[i / (c.size() / 2)].bulk_density *
              std::pow(fine.grid_spacing, 3);
  const auto x = oz_two_grid_energy(q, 12);
  check(x.coarse_residual <= q.convergence_threshold && x.coarse_iterations > 0,
        "coarse solve");
  if (identity) {
    check(std::abs(x.energy - full.energy) < 1e-12 &&
              std::abs(x.direct_moment - moment) < 1e-12,
          "independent sites");
    check(x.correction_iterations == 0 && x.fine_residual < 1e-12,
          "zero correction");
  } else {
    const auto control = oz_two_grid_energy(q, 0);
    check(x.correction_iterations > 0 && x.correction_iterations <= 12 &&
              control.correction_iterations == 0,
          "correction budget");
    check(std::abs(x.energy - full.energy) < 1e-6 &&
              std::abs(x.direct_moment - moment) < 1e-3,
          "coupled sites");
    check(x.fine_residual > q.convergence_threshold &&
              x.fine_residual < control.fine_residual,
          "unmixed defect");
  }
}

void rejected(SolvationRequest q) {
  try {
    (void)oz_two_grid_energy(q, 1);
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid two-grid request accepted");
}
} // namespace

int main() {
  Kokkos::ScopeGuard runtime;
  auto q = fixture();
  compare(q, true);
  auto &v = q.solvent.rism_radial_susceptibility.values;
  for (int i = 0; i < 16; ++i) {
    double x = std::exp(-.08 * i * i);
    v[i] -= .45 * x;
    v[48 + i] -= .35 * x;
    v[16 + i] = .2 * x;
    v[32 + i] = .1 * x;
  }
  compare(q, false);
  auto bad = q;
  bad.max_iterations = 1;
  bool failed = false;
  try {
    (void)oz_two_grid_energy(bad, 3);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  check(failed, "unconverged coarse solve accepted");
  bad = q;
  bad.derivatives = DerivativeLevel::Gradient;
  rejected(bad);
  bad = q;
  bad.rism_apply_xvv_k0_correction = true;
  rejected(bad);
  bad = q;
  bad.rism_closure = RismClosure::HNC;
  rejected(bad);
  bad = q;
  bad.parallel.backend = ParallelBackend::Serial;
  rejected(bad);
  bad = q;
  bad.solvent.rism_radial_susceptibility.wave_number_spacing = .5;
  rejected(bad);
}
