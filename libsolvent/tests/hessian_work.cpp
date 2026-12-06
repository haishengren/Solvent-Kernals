#include <SolventKernals/HessianWork.hpp>
#include <SolventKernals/SolventKernals.hpp>
#include <libsolvent/derivatives.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace sk = SolventKernals;
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

template<class Error, class F> void rejects(F f, const char* why) {
  try { f(); } catch (const Error&) { return; }
  throw std::runtime_error(why);
}
double max_error(const std::vector<double>& a, const std::vector<double>& b) {
  require(a.size() == b.size(), "incorrect square matrix size");
  double error = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "nonfinite matrix");
    error = std::max(error, std::abs(a[i] - b[i]));
  }
  return error;
}

void check_oz_columns() {
  // One displaced Lennard-Jones site in a periodic 4^3 test liquid. A
  // symmetric off-origin susceptibility couples cells along x. These are
  // finite-grid numerical curvatures, not molecular hydration measurements.
  sk::SolvationRequest oz;
  oz.model = sk::ModelKind::RISM3D;
  oz.derivatives = sk::DerivativeLevel::Hessian;
  oz.rism_equation = sk::RismEquation::OrnsteinZernike;
  oz.grid_points = 4;
  oz.grid_spacing = 1.0;
  oz.molecule.atoms = {{6, 0.0, 1.5, {0.1, -0.2, 0.05}, 1.0, 0.001}};
  oz.solvent.rism_sites = {{"probe", 0.0, 0.03, 1.0, 1.0, 0.001}};
  auto& chi = oz.solvent.rism_bulk_susceptibility;
  chi.assign(64, 0.0);
  chi[0] = 1.0;
  chi[1] = chi[3] = 0.01;

  oz.parallel.backend = sk::ParallelBackend::Serial;
  const sk::HessianPlan direct(oz);
  oz.parallel.backend = sk::ParallelBackend::Kokkos;
  const sk::HessianPlan fft(oz);
  const auto complete = sk::evaluate(oz);
  require(complete.converged && complete.rism_response_spectrum_bytes > 0 &&
          complete.hessian_source == sk::HessianSource::CentralDifferenceReference &&
          complete.hessian.size() == 9,
          "expected a converged, finite-difference Kokkos-FFT OZ Hessian");
  sk::HessianAssembly assembly(fft);
  for (std::size_t j : {2u, 0u, 1u}) {
    auto col = (j == 1 ? fft : direct).evaluate_column(j);
    assembly.add(col.index, col.values);
  }
  const auto mixed = assembly.finish();
  const double difference = max_error(mixed, complete.hessian);
  double peak = 0;
  for (double x : mixed) peak = std::max(peak, std::abs(x));
  require(peak > 1e-5 && difference < 1e-9, "mixed direct/FFT OZ curvature mismatch");
  std::cout << "oz_columns=" << direct.size() << " max_abs_curvature=" << peak
            << " max_abs_delta_complete_fft=" << difference << " eV/angstrom^2\n";
}

}

int main(int argc, char** argv) try {
  sk::SolvationRequest mol;
  mol.molecule.atoms = {{6, 0.4, 1.6, {-0.7, 0.12, -0.18}},
                        {1, -0.3, 1.2, {0.9, -0.13, 0.25}}};
  mol.solvent = sk::solvent_parameters("water");
  mol.derivatives = sk::DerivativeLevel::Hessian;
  mol.electrostatic_sources = {{{0.2, -0.1, 0.1}, 0.32},
                                {{-0.9, 0.2, 0.8}, -0.55}};
  mol.reaction_potential_points = {{0.8, 1.0, -0.3}};
  mol.parallel.backend = sk::ParallelBackend::Serial;
  const double step = 2e-4;
  const sk::HessianPlan cpu(mol, step);
  const auto reference = libsolvent::finite_difference_hessian_reference(mol, step);
  const auto first = cpu.evaluate_column(0);
  require(!Kokkos::is_initialized(), "CPU column started Kokkos");
  mol.parallel.backend = sk::ParallelBackend::Kokkos;
  const sk::HessianPlan kernel(mol, step);
  rejects<std::logic_error>([&]{kernel.evaluate_column(0);}, "Kokkos column silently fell back");
  rejects<std::invalid_argument>([&]{sk::HessianPlan bad(mol, 0);}, "zero step accepted");
  rejects<std::out_of_range>([&]{cpu.evaluate_column(cpu.size());}, "column index not checked");
  {
    auto misplaced = mol;
    misplaced.parallel.backend = sk::ParallelBackend::MPI;
    rejects<std::invalid_argument>([&]{sk::HessianPlan bad(misplaced);}, "MPI backend accepted");
  }
  Kokkos::ScopeGuard runtime(argc, argv);
  const auto local = sk::evaluate(mol);
  require(local.hessian_source == sk::HessianSource::CentralDifferenceReference, "fixture must use numerical Hessian");

  sk::HessianAssembly merger(cpu);
  const std::size_t n = cpu.size();
  require(n == 6 && first.index == 0 && first.values.size() == n, "column layout");
  rejects<std::logic_error>([&]{merger.finish();}, "missing columns accepted");
  rejects<std::out_of_range>([&]{merger.add(n, first.values);}, "invalid received index accepted");
  rejects<std::invalid_argument>([&]{merger.add(0, {});}, "empty column accepted");
  auto invalid = first.values;
  invalid.back() = std::numeric_limits<double>::quiet_NaN();
  rejects<std::invalid_argument>([&]{merger.add(0, invalid);}, "nonfinite column accepted");
  // Simulate out-of-order delivery from two kinds of local worker.
  for (std::size_t j=n; j-->1;) {
    auto col = (j%2 ? kernel : cpu).evaluate_column(j);
    merger.add(col.index, col.values);
  }
  rejects<std::logic_error>([&]{merger.finish();}, "last missing column accepted");
  merger.add(first.index, first.values);
  rejects<std::invalid_argument>([&]{merger.add(first.index, first.values);}, "duplicate accepted");
  const auto mixed = merger.finish();
  rejects<std::logic_error>([&]{merger.finish();}, "assembly finished twice");
  const double e_ref = max_error(mixed, reference), e_local = max_error(mixed, local.hessian);
  require(e_ref < 1e-7 && e_local < 1e-7, "distributed Hessian disagrees with full solves");
  for (std::size_t i=0; i<n; ++i)
    for (std::size_t j=0; j<n; ++j)
      require(mixed[i*n+j] == mixed[j*n+i], "assembled Hessian not symmetric");
  require(mol.derivatives == sk::DerivativeLevel::Hessian && mol.reaction_potential_points.size()==1 &&
          mol.molecule.atoms[0].position.x == -0.7 && mol.electrostatic_sources[0].position.x == 0.2,
          "work plan mutated physical inputs or output request");
  std::cout << "columns=" << n << " max_abs_delta_reference=" << e_ref
            << " max_abs_delta_complete_kernel=" << e_local << " eV/angstrom^2\n";
  check_oz_columns();
  return 0;
} catch(const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
