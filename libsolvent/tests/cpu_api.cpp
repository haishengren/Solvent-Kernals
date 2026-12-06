#include <SolventKernals/Cpu.hpp>
#include <libsolvent/model.hpp>
#include <libsolvent/solvent.hpp>
#include <Kokkos_Core.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace sk = SolventKernals;

namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
template<class F> void rejects(F&& call) {
  try { call(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("incompatible CPU request was accepted");
}
}

int main(int argc, char** argv) try {
  sk::Molecule m;
  m.atoms = {{8, -0.834, 1.52, {0, 0, 0}}, {1, 0.417, 1.20, {0.7572, 0.5860, 0}},
             {1, 0.417, 1.20, {-0.7572, 0.5860, 0}}};

  sk::SolvationRequest q;
  q.molecule = m;
  q.solvent = libsolvent::solvent_parameters("water");
  auto reference = q;
  reference.parallel.backend = libsolvent::ParallelBackend::Serial;
  auto one = sk::solvate_cpu(m);
  require(one.converged && one.gradient.empty() && one.energy == libsolvent::solve(reference).energy,
          "single-call default is not the serial aqueous IEFPCM energy");

  q.model = sk::ModelKind::COSMO;
  q.solvent = libsolvent::solvent_parameters("methanol");
  q.derivatives = sk::DerivativeLevel::Gradient;
  q.reaction_potential_points = {{0.1, -0.2, 0.05}};
  reference = q;
  reference.parallel.backend = libsolvent::ParallelBackend::Serial;
  auto r = libsolvent::solve(reference);
  auto a = sk::evaluate_cpu(q);
  auto b = sk::solvate_cpu(m, "methanol", sk::ModelKind::COSMO, sk::DerivativeLevel::Gradient);
  require(a.converged && b.converged && std::isfinite(a.energy) && a.energy == r.energy &&
          b.energy == r.energy && a.reaction_potential == r.reaction_potential &&
          a.reaction_potential.size() == 1 && a.gradient.size() == m.atoms.size() &&
          b.gradient.size() == m.atoms.size(), "CPU physical settings or outputs were lost");
  for (std::size_t i=0; i<m.atoms.size(); ++i) {
    require(libsolvent::norm(a.gradient[i]-r.gradient[i]) == 0 &&
            libsolvent::norm(b.gradient[i]-r.gradient[i]) == 0, "CPU gradient mismatch");
  }
  require(q.parallel.backend == libsolvent::ParallelBackend::Auto && !Kokkos::is_initialized(),
          "CPU call changed the caller request or initialized Kokkos");
  rejects([&] { sk::solvate_cpu(m, "water", sk::ModelKind::RISM3D); });
  for (int i=0; i<5; ++i) {
    auto invalid=q;
    if (i==0) invalid.parallel.backend=libsolvent::ParallelBackend::Kokkos;
    if (i==1) invalid.parallel.accelerator=libsolvent::Accelerator::CUDA;
    if (i==2) invalid.parallel.world_size=2;
    if (i==3) invalid.parallel.threads_per_rank=2;
    if (i==4) invalid.parallel.device_id=0;
    rejects([&] { sk::evaluate_cpu(invalid); });
  }

  // A live Kokkos host must not change the dispatch of the serial API.
  Kokkos::ScopeGuard host(argc, argv);
  q.molecule.atoms.resize(1);
  q.derivatives = sk::DerivativeLevel::Energy;
  q.continuum_cavity = libsolvent::ContinuumCavity::SWIG;
  q.continuum_solver = libsolvent::ContinuumSolver::DenseCollocation;  // SWIG dense requires Serial
  require(sk::evaluate_cpu(q).converged && Kokkos::is_initialized() &&
          q.parallel.backend == libsolvent::ParallelBackend::Auto,
          "CPU call did not remain serial in a Kokkos host");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
