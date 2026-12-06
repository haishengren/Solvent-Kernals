#include <SolventKernals/SolventKernals.hpp>
#include <libsolvent/model.hpp>
#include <Kokkos_Core.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace sk = SolventKernals;

void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

void close(double a, double b, double tolerance, const char* what) {
  if (!(std::abs(a-b) <= tolerance)) {
    std::cerr << what << ": " << a << " versus " << b << '\n';
    throw std::runtime_error(what);
  }
}

int main(int argc, char** argv) try {
  sk::SolvationRequest pcm;
  pcm.molecule.atoms = {{6, 0.4, 1.6, {-0.7, 0.12, -0.18}},
                        {1, -0.3, 1.2, {0.9, -0.13, 0.25}}};
  pcm.solvent = sk::solvent_parameters("water");
  pcm.derivatives = sk::DerivativeLevel::Gradient;
  bool refused = false;
  try { (void)sk::evaluate(pcm); } catch (const std::logic_error&) { refused = true; }
  require(refused && !Kokkos::is_initialized(), "kernel must not initialize Kokkos");

  Kokkos::ScopeGuard runtime(argc, argv);
  for (const auto model : {sk::ModelKind::IEFPCM, sk::ModelKind::COSMO, sk::ModelKind::SMD}) {
    pcm.model = model;
    pcm.parallel.backend = sk::ParallelBackend::Auto;
    const auto actual = sk::evaluate(pcm);
    pcm.parallel.backend = sk::ParallelBackend::Serial;
    const auto reference = libsolvent::solve(pcm);
    require(actual.converged && reference.converged && actual.gradient.size() == 2 &&
            reference.gradient.size() == 2, "continuum did not converge or return two gradients");
    close(actual.energy, reference.energy, 1e-8, "continuum energy (eV)");
    for (std::size_t i = 0; i < actual.gradient.size(); ++i)
      close(libsolvent::norm(actual.gradient[i]-reference.gradient[i]), 0, 1e-8,
            "continuum gradient (eV/Angstrom)");
  }
  // A synthetic periodic susceptibility isolates the numerical convolution;
  // displaced symmetric peaks exercise cell ordering and FFT normalization.
  sk::SolvationRequest oz;
  oz.model = sk::ModelKind::RISM3D;
  oz.grid_points = 4;
  oz.grid_spacing = 1.0;
  oz.molecule.atoms = {{6, 0.0, 1.5, {0.1, -0.2, 0.05}, 1.0, 0.001}};
  oz.solvent.rism_sites = {{"probe", 0.0, 0.03, 1.0, 1.0, 0.001}};
  auto& chi = oz.solvent.rism_bulk_susceptibility;
  chi.assign(64, 0.0);
  chi[0] = 1.0;
  chi[1] = chi[3] = 0.01;

  const auto fft = sk::evaluate(oz);
  oz.parallel.backend = sk::ParallelBackend::Serial;
  const auto real = libsolvent::solve(oz);
  require(fft.converged && real.converged && fft.rism_response_spectrum_bytes > 0 &&
          real.rism_response_spectrum_bytes == 0, "OZ local FFT / direct routes");
  close(fft.energy, real.energy, 1e-10, "OZ energy (eV)");
  require(fft.solvent_density.size() == 64 && real.solvent_density.size() == 64,
          "OZ grid shape");
  for (std::size_t cell = 0; cell < 64; ++cell)
    close(fft.solvent_density[cell], real.solvent_density[cell], 1e-10, "OZ site density");

  // Legacy Auto used to evaluate this unsupported combination on the CPU.
  // The kernel API must honor Kokkos dispatch even with its default options.
  auto pair = oz;
  pair.rism_equation = sk::RismEquation::ReferenceFunctional;
  pair.solvent.rism_bulk_susceptibility.clear();
  pair.solvent.rism_sites.push_back(pair.solvent.rism_sites.front());
  pair.solvent.rism_site_convolution_kernels.assign(4 * 64, 0.0);
  pair.parallel.backend = sk::ParallelBackend::Auto;
  pair.parallel.distributed_fft = false;
  bool refused_pair = false;
  try { (void)sk::evaluate(pair); }
  catch (const std::invalid_argument& e) {
    refused_pair = std::string(e.what()).find("require distributed_fft=true") != std::string::npos;
  }
  require(refused_pair, "unsupported Kokkos pair-kernel request fell back to serial");

  libsolvent::finalize_parallel(); // legacy helper cannot finalize a host runtime
  require(Kokkos::is_initialized(), "host lost ownership of Kokkos");
  pcm.parallel.backend = sk::ParallelBackend::MPI;
  try { (void)sk::evaluate(pcm); } catch (const std::invalid_argument&) { return 0; }
  throw std::runtime_error("non-local request accepted");
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
