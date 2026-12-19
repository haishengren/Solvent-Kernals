#include "SolventKernals/SurfaceLayers.hpp"
#include "libsolvent/libsolvent.hpp"
#include "swig_gaussian_kernel.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace libsolvent;

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void check_gaussian_branches() {
  // Compare with the untouched dense kernel, including the coincidence limit,
  // both sides of the two dispatch boundaries and strongly separated Gaussians.
  for (double z : {0.5, 1.0, 4.0})
    for (double t : {0.0, 1e-7, std::nextafter(.05, 0.), .05,
                     std::nextafter(.05, 1.), .4, 2.0, 6.0,
                     std::nextafter(8.0, 0.), 8., std::nextafter(8.0, 9.), 28., 800.}) {
      const auto r = t/z;
      const auto dense = gaussian_coulomb_kernel(z, r);
      for (bool single : {false, true})
        require(detail::swig_action_coefficient(z, r, single) ==
                (single ? dense.potential : dense.radial_coefficient),
                "SWIG matvec coefficient differs from dense Gaussian kernel");
    }
}

void check_surface_layers() {
  using SolventKernals::surface_layers;
  surface_layers({}, {}, {});
  std::array<SwigSurfacePoint, 2> p{{
    {{0, 0, 0}, {1, 0, 0}, 0, 1., 0., .25, 2.},
    {{0, 0, 0}, {0, 1, 0}, 1, 2., 0., 1., 3.}
  }};
  std::array<double, 4> s{}, d{};
  for (double x : {0., 1e-9, 0.5, 8.}) {
    p[1].position = {x, 2*x, 0.};
    surface_layers(p, s, d);
    const auto pair = gaussian_coulomb_kernel(combined_gaussian_exponent(2., 3.), norm(p[1].position));
    require(s[1] == s[2] && std::abs(s[1]-pair.potential) < 1e-14 &&
            std::abs(d[1]+2*x*pair.radial_coefficient) < 1e-14 &&
            std::abs(d[2]-x*pair.radial_coefficient) < 1e-14,
            "SWIG layer pair or source-normal orientation");
    require(std::abs(s[0]+8*d[0]) < 1e-14 && std::abs(s[3]+4*d[3]) < 1e-14,
            "SWIG layer diagonal exposure and radius");
  }
  auto invalid = [&](std::span<double> out) {
    try { surface_layers(p, s, out); }
    catch (const std::invalid_argument&) { return true; }
    return false;
  };
  require(invalid(s) && invalid(std::span{d}.first(3)), "SWIG output bounds");
  p[1].exposure = 0.;
  require(invalid(d), "SWIG layers must reject inactive points");
}

void check_solve() {
  SolvationRequest request;
  request.molecule.atoms = {{8, -.61, 1.52, {.1, -.12, .04}},
                            {1, .42, 1.20, {.93, .29, -.11}}};
  request.solvent = solvent_parameters("water");
  request.continuum_cavity = ContinuumCavity::SWIG;
  request.derivatives = DerivativeLevel::Gradient;
  request.parallel.backend = ParallelBackend::Serial;
  request.reaction_potential_points = {{-.51, .38, .07}, {2.62, .48, -.20}};
  const auto geometry = swig_cavity_surface(request);
  std::size_t buried = 0, transition = 0;
  for (const auto& p : geometry.points) {
    buried += p.exposure == 0;
    transition += p.exposure > 0 && p.exposure < 1;
  }
  require(geometry.points.size() == 604 && buried && transition, "invalid SWIG test cavity");

  for (auto model : {ModelKind::COSMO, ModelKind::IEFPCM}) {
    request.model = model;
    request.parallel.backend = ParallelBackend::Serial;
    request.continuum_solver = ContinuumSolver::DenseCollocation;
    const auto dense = solve(request);
    for (auto backend : {ParallelBackend::Serial, ParallelBackend::Kokkos}) {
      request.parallel.backend = backend;
      request.continuum_solver = ContinuumSolver::MatrixFree;
      const auto mf = solve(request);
      require(mf.converged && mf.iterations > 0 &&
              mf.residual <= request.continuum_iteration.relative_tolerance,
              "matrix-free true residual outside tolerance");
      require(mf.gradient.size() == 2 && dense.gradient.size() == 2 &&
              mf.reaction_potential.size() == 2 && dense.reaction_potential.size() == 2,
              "incorrect response dimensions");
      double gradient_error = 0., phi_error = 0.;
      for (std::size_t i = 0; i < mf.gradient.size(); ++i) {
        const auto e = norm(mf.gradient[i] - dense.gradient[i]);
        require(std::isfinite(e), "non-finite gradient");
        gradient_error = std::max(gradient_error, e);
      }
      for (std::size_t i = 0; i < mf.reaction_potential.size(); ++i) {
        const auto e = std::abs(mf.reaction_potential[i] - dense.reaction_potential[i]);
        require(std::isfinite(e), "non-finite reaction potential");
        phi_error = std::max(phi_error, e);
      }
      const double energy_error = std::abs(mf.energy - dense.energy);
      std::cout << (model == ModelKind::COSMO ? "COSMO" : "IEFPCM")
                << (backend == ParallelBackend::Serial ? " host" : " Kokkos")
                << ": zero-exposure=" << buried << ", transition=" << transition
                << ", |dE|=" << energy_error << " eV, max |dG|=" << gradient_error
                << " eV/A, max |dPhi|=" << phi_error << " eV/e, residual=" << mf.residual << '\n';
      require(energy_error < 2e-9 && gradient_error < 1e-8 && phi_error < 1e-8,
              "matrix-free observable differs from dense LU");
    }
  }

  request.continuum_iteration.max_iterations = request.continuum_iteration.restart = 1;
  for (auto backend : {ParallelBackend::Serial, ParallelBackend::Kokkos}) {
    request.parallel.backend = backend;
    bool refused = false;
    try { (void)solve(request); }
    catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find("did not converge") != std::string::npos;
    }
    require(refused, "a failed SWIG solve must report nonconvergence");
  }
}

}  // namespace

int main(int argc, char** argv) try {
  check_surface_layers();
  Kokkos::ScopeGuard host(argc, argv);
  check_gaussian_branches();
  check_solve();
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
