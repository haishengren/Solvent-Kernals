#include "rism_oz_internal.hpp"
#include <Kokkos_Core.hpp>
#include <SolventKernals/KhChargingPath.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <libsolvent/model.hpp>
#include <libsolvent/rism_io.hpp>
#include <libsolvent/solvent.hpp>
#include <numeric>
#include <stdexcept>
using namespace libsolvent;
using namespace SolventKernals::research;
namespace {
using V = std::vector<double>;
void check(bool ok, const char *m) {
  if (!ok)
    throw std::runtime_error(m);
}
SolvationRequest model() {
  SolvationRequest q;
  q.model = ModelKind::RISM3D;
  q.grid_points = 6;
  q.grid_spacing = 1.;
  q.solvent.rism_sites = {{"probe", .17, .04, 1., .6, .0003}};
  auto &r = q.solvent.rism_radial_susceptibility;
  r.sample_count = 8;
  r.wave_number_spacing = 1.;
  r.values.assign(8, 1.);
  q.molecule.atoms = {{6, 0., 1.7, {-1.24, .18, -.17}, 1.8, .003},
                      {8, 0., 1.5, {1.08, -.26, .31}, .7, .0004}};
  q.rism_minimum_distance = .8;
  q.rism_mixing = 1.;
  q.max_iterations = 1000;
  q.convergence_threshold = 1e-12;
  q.parallel.backend = ParallelBackend::Serial;
  return q;
}
SolvationRequest at(SolvationRequest q, const V &dq, double t) {
  for (std::size_t i = 0; i < dq.size(); ++i)
    q.molecule.atoms[i].charge += t * dq[i];
  return q;
}
// Independent closed-form ideal-susceptibility free energy; no response
// library, nonlinear iteration or conjugate used to obtain this reference.
double ideal(const SolvationRequest &q) {
  const double kT = 8.617333262145e-5 * q.solvent.temperature;
  const auto &s = q.solvent.rism_sites[0];
  const auto n = q.grid_points;
  const auto shift = (n - 1) * q.grid_spacing / 2;
  double e = 0;
  for (std::size_t k = 0; k < n * n * n; ++k) {
    double u = 0;
    for (const auto &a : q.molecule.atoms) {
      const auto r = std::max(
          q.rism_minimum_distance,
          std::hypot(
              double(k % n) * q.grid_spacing - shift - a.position.x,
              double((k / n) % n) * q.grid_spacing - shift - a.position.y,
              double(k / (n * n)) * q.grid_spacing - shift - a.position.z));
      const double lj = std::pow((a.rism_lj_sigma + s.lj_sigma) / (2 * r), 6);
      u += 14.3996454784255 * a.charge * s.charge / r +
           4 * std::sqrt(a.rism_lj_epsilon * s.lj_epsilon) * lj * (lj - 1);
    }
    const double b = -u / kT;
    e += kT * s.bulk_density * std::pow(q.grid_spacing, 3) *
         (b <= 0 ? -std::expm1(b) : -b - .5 * b * b);
  }
  return e;
}
void regress(ParallelBackend backend) {
  auto q = model();
  q.parallel.backend = backend;
  const V dq{.07, -.07};
  KhChargingPath path(q, dq);
  for (int i = 0; i <= 12; ++i) {
    const double t = i / 12.;
    const auto w = path.window(t);
    const double e = ideal(at(q, dq, t));
    check(w.lower_eV <= e + 1e-13 && w.upper_eV >= e - 1e-13,
          "missed analytic ideal-fluid free energy");
  }
  const auto before = path.window(.4);
  path.add_anchor(.4);
  path.add_anchor(.4);
  const auto after = path.window(.4);
  check(path.anchor_count() == 3 && before.upper_eV - before.lower_eV > 1e-6 &&
            after.upper_eV - after.lower_eV < 1e-10,
        "anchor refinement");
  auto r = path.relaxation();
  check(r.forward_eV > 0 && r.reverse_eV > 0 &&
            std::abs(r.forward_eV - r.reverse_eV) > 1e-5 &&
            std::abs(r.forward_eV - r.reverse_eV - r.asymmetry_by_site_eV[0]) <
                1e-10,
        "closure asymmetry");
  // Independent frozen works from the ideal analytic free energy and its
  // endpoint derivatives, not from the path's symmetry decomposition.
  const auto E = [&](double t) { return ideal(at(q, dq, t)); };
  const double dt = 1e-5, de = E(1) - E(0);
  check(std::abs(r.forward_eV - ((E(dt) - E(-dt)) / (2 * dt) - de)) < 1e-8 &&
            std::abs(r.reverse_eV - (de - (E(1 + dt) - E(1 - dt)) / (2 * dt))) <
                1e-8,
        "absolute frozen work");
  KhChargingPath null_path(q, {0., 0.});
  check(null_path.relaxation().forward_eV == 0 &&
            null_path.relaxation().reverse_eV == 0,
        "zero perturbation");
  auto loose = q;
  loose.convergence_threshold = 1e-5;
  bool unresolved = false;
  try {
    KhChargingPath tiny(loose, {1e-10, -1e-10});
    (void)tiny.relaxation();
  } catch (const std::runtime_error &ex) {
    unresolved = std::string(ex.what()).find("unresolved") != std::string::npos;
  }
  check(unresolved, "unresolved frozen work must not be reported as resolved");
  KhChargingPath reverse(at(q, dq, 1), V{-.07, .07});
  auto rev = reverse.relaxation();
  check(std::abs(rev.forward_eV - r.reverse_eV) < 1e-11 &&
            std::abs(rev.reverse_eV - r.forward_eV) < 1e-11,
        "path reversal");
  bool bad = false;
  try {
    path.window(-.1);
  } catch (const std::invalid_argument &) {
    bad = true;
  }
  check(bad, "bad fraction");
  bad = false;
  try {
    KhChargingPath x(q, V{0., 1.});
  } catch (const std::invalid_argument &) {
    bad = true;
  }
  check(bad, "nonneutral path");
  q.solvent.rism_radial_susceptibility.values[0] = -.2;
  bad = false;
  try {
    KhChargingPath x(q, dq);
  } catch (const std::invalid_argument &) {
    bad = true;
  }
  check(bad, "indefinite susceptibility");
}
} // namespace
int main(int argc, char **argv) try {
  regress(ParallelBackend::Serial);
  auto q = model();
  q.parallel.backend = ParallelBackend::Auto;
  auto auto_path = std::make_unique<KhChargingPath>(q, V{.06, -.06});
  Kokkos::ScopeGuard guard(argc, argv);
  auto_path->add_anchor(.5);
  auto_path.reset();
  regress(ParallelBackend::Kokkos);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
