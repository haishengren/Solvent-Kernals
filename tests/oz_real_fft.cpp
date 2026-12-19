#include <libsolvent/model.hpp>
#include <libsolvent/rism_oz_stages.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>

using namespace libsolvent;

namespace {
void close(double a, double b, double tol, const char* label) {
  if (!(std::abs(a - b) <= tol))
    throw std::runtime_error(std::string(label) + ": " + std::to_string(a) +
                             " vs " + std::to_string(b));
}

void compare(const std::vector<double>& a, const std::vector<double>& b,
             double tol, const char* label) {
  if (a.empty() || a.size() != b.size()) throw std::runtime_error(label);
  for (std::size_t i = 0; i < a.size(); ++i) close(a[i], b[i], tol, label);
}

SolvationRequest fixture(std::size_t n, bool radial) {
  SolvationRequest q;
  q.model = ModelKind::RISM3D;
  q.parallel.backend = ParallelBackend::Kokkos;
  q.grid_points = n;
  q.grid_spacing = 1.0;
  q.molecule.atoms = {{1, 0.002, 1.0, {0.17, -0.23, 0.14}, 0.8, 0.0004},
                      {1,-0.002, 1.0, {-0.37, 0.32,-0.19}, 0.7, 0.0003}};
  q.solvent.rism_sites = {{"A", 0.10, 0.03, 1, 0.8, 0.0003},
                          {"B",-0.10, 0.03, 1, 0.9, 0.0002}};
  q.rism_charge_smearing = 0.48;
  q.reaction_potential_points = {{0.21, -0.17, 1.07}};
  q.convergence_threshold = 1e-11;
  q.max_iterations = 400;
  q.derivatives = DerivativeLevel::Gradient;
  const std::size_t cells = n*n*n;
  if (radial) {
    auto& r = q.solvent.rism_radial_susceptibility;
    r.wave_number_spacing = 0.4;
    r.sample_count = 20;
    for (std::size_t p = 0; p < 4; ++p)
      for (std::size_t k = 0; k < r.sample_count; ++k)
        r.values.push_back((p == 0 || p == 3 ? 1.0 : 0.0) +
                           0.025 / (1.0 + k));
  } else {
    auto& chi = q.solvent.rism_bulk_susceptibility;
    chi.assign(4*cells, 0.0);
    chi[0] = chi[3*cells] = 1.0;
    // The reciprocal partner is the opposite displacement in the OTHER
    // channel. The two off-diagonal spectra genuinely have imaginary parts.
    chi[cells + n*n + 2*n + 1] = 0.06;
    chi[2*cells + (n-1)*n*n + (n-2)*n + n-1] = 0.06;
  }
  return q;
}

// Direct real part of the full periodic inverse DFT of the Gaussian Coulomb
// tail. At even N, +N/2 and -N/2 alias on one or more axes. A shifted charge
// has a complex phase there; simply truncating its full spectrum is incorrect.
double bare_tail(const SolvationRequest& q, std::size_t site, std::size_t cell) {
  const int n = static_cast<int>(q.grid_points);
  const double dx = q.grid_spacing, center = (n - 1) * dx / 2;
  const Vec3 point{(cell % n)*dx - center,
                   ((cell / n) % n)*dx - center,
                   (cell / (n*n))*dx - center};
  double result = 0.0;
  auto wave = [&](int k) { return (k <= n/2 ? k : k-n) *
                                   (2*std::numbers::pi/(n*dx)); };
  for (int z = 0; z < n; ++z) for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) {
    const double kx = wave(x), ky = wave(y), kz = wave(z);
    const double k2 = kx*kx + ky*ky + kz*kz;
    if (k2 == 0) continue;
    double sum = 0.0;
    for (const auto& a : q.molecule.atoms) {
      const auto d = point-a.position;
      sum += a.charge*std::cos(kx*d.x + ky*d.y + kz*d.z);
    }
    result += sum*std::exp(-0.25*q.rism_charge_smearing*q.rism_charge_smearing*k2)/k2;
  }
  return -result*4*std::numbers::pi*14.3996454784255*q.solvent.rism_sites[site].charge /
         (8.617333262145e-5*q.solvent.temperature*std::pow(n*dx, 3));
}

void check_tail(SolvationRequest q) {
  RismOzStageProgram bare(q);
  bare.execute(RismOzStage::Potential);
  const auto all = bare.stage_data().direct_correlation;
  q.rism_long_range_treatment = RismLongRangeTreatment::IonicSolvent;
  q.solvent.rism_inverse_debye_length = 0.37;
  RismOzStageProgram screened(q);
  screened.execute(RismOzStage::Potential);
  const auto short_range = screened.stage_data().direct_correlation;
  const auto cells = q.grid_points*q.grid_points*q.grid_points;
  for (std::size_t i = 0; i < all.size(); ++i)
    close(all[i]-short_range[i], bare_tail(q, i/cells, i%cells), 2e-13,
          "off-grid analytic tail vs full DFT");
}

// Tight ordinary energy is the independent on-shell control. Deliberately
// stop early to distinguish a stationary functional from the on-shell form.
void check_stationary(SolvationRequest q) {
  const auto ref = solve(q);
  q.convergence_threshold = 1e-4;
  const auto ordinary = solve(q);
  q.rism_iteration.stationary_energy = true;
  const auto revised = solve(q);
  if (!ref.converged || !ordinary.converged || !revised.converged ||
      revised.iterations != ordinary.iterations)
    throw std::runtime_error("stationary iteration contract");
  compare(revised.solvent_density, ordinary.solvent_density, 1e-14, "unchanged density");
  compare(revised.reaction_potential, ordinary.reaction_potential, 1e-14, "unchanged reaction");
  if (!(std::abs(revised.energy - ref.energy) < 0.05 * std::abs(ordinary.energy - ref.energy)))
    throw std::runtime_error("stationary residual cancellation");
  q.parallel.backend = ParallelBackend::Serial;
  close(solve(q).energy, revised.energy, 1e-12, "stationary FFT vs direct");
}

void check_solve(SolvationRequest q, bool radial) {
  const std::size_t n = q.grid_points;
  const auto fft = solve(q);
  q.parallel.backend = ParallelBackend::Serial;
  const auto reference = solve(q);
  if (!fft.converged || !reference.converged ||
      fft.rism_response_spectrum_bytes != 4*n*n*(n/2+1)*sizeof(double)*(radial?1:2))
    throw std::runtime_error("FFT convergence or half-spectrum size");
  close(fft.energy, reference.energy, 2e-12, "energy (eV)");
  compare(fft.solvent_density, reference.solvent_density, 3e-12, "density");
  compare(fft.rism_direct_correlation, reference.rism_direct_correlation, 8e-11, "c");
  compare(fft.rism_total_correlation, reference.rism_total_correlation, 8e-11, "h");
  compare(fft.reaction_potential, reference.reaction_potential, 2e-10, "potential");
  if (fft.gradient.size() != 2 || reference.gradient.size() != 2)
    throw std::runtime_error("gradient shape");
  for (std::size_t i = 0; i < fft.gradient.size(); ++i)
    close(norm(fft.gradient[i]-reference.gradient[i]), 0.0, 2e-11, "force");
  if (q.derivatives == DerivativeLevel::Hessian)
    compare(fft.hessian, reference.hessian, 2e-8, "central-difference Hessian");
}
} // namespace

int main(int argc, char** argv) try {
  Kokkos::ScopeGuard guard(argc, argv);
  for (auto n : {5u, 6u}) {
    auto q = fixture(n, false);
    for (auto closure : {RismClosure::HNC, RismClosure::KH}) {
      auto probe = q;
      probe.rism_closure = closure;
      check_stationary(probe);
      probe.molecule.atoms[1].charge = 0.002;
      probe.rism_apply_xvv_k0_correction = true;
      probe.solvent.rism_background_correction = {0.23, -0.41};
      check_stationary(probe);
    }
    check_tail(q);
    check_solve(q, false);
    q.rism_long_range_treatment = RismLongRangeTreatment::IonicSolvent;
    q.solvent.rism_inverse_debye_length = 0.37;
    check_solve(q, false); // reciprocal split, nonzero dipole
    q.molecule.atoms[1].charge = 0.0;
    check_solve(q, false); // nonneutral, complete-c real-space fallback
    q = fixture(n, true);
    if (n == 5) q.derivatives = DerivativeLevel::Hessian;
    check_solve(q, true); // compare with the independent separable direct DFT
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
