#include "libsolvent/libsolvent.hpp"

#include <iomanip>
#include <iostream>
#include <charconv>
#include <stdexcept>

int main(int argc, char** argv) {
  using namespace libsolvent;
  // PySCF's default H van der Waals radius is 1.1 A in this setup.  The
  // common 1.4 A probe therefore gives a 2.5 A spherical cavity.
  Molecule proton{{{1, 1.0, 1.1, {0.0, 0.0, 0.0}}}};
  SolvationRequest request{proton, solvent_parameters("water"),
                           ModelKind::IEFPCM, DerivativeLevel::Energy, 128};
  bool explicit_surface = false;
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    if (option == "--swig") {
      request.continuum_cavity = ContinuumCavity::SWIG;
      request.continuum_solver = ContinuumSolver::DenseCollocation;
    } else if (option == "--surface" && i + 1 < argc) {
      const std::string value = argv[++i];
      const auto [end, error] = std::from_chars(
          value.data(), value.data() + value.size(), request.surface_points_per_atom);
      if (error != std::errc{} || end != value.data() + value.size() ||
          request.surface_points_per_atom < 4) return 2;
      explicit_surface = true;
    } else {
      std::cerr << "usage: libsolvent_pcm_crosscheck [--swig] [--surface N]\n";
      return 2;
    }
  }
  if (explicit_surface && request.continuum_cavity == ContinuumCavity::SWIG)
    request.swig.lebedev_points = request.surface_points_per_atom;
  request.parallel.backend = ParallelBackend::Serial;
  try {
    std::cout << std::setprecision(15)
              << "libsolvent-iefpcm-hplus-eV=" << solve(request).energy << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
