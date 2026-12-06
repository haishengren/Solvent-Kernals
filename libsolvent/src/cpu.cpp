#include <SolventKernals/Cpu.hpp>
#include <libsolvent/model.hpp>
#include <libsolvent/solvent.hpp>
#include <stdexcept>

namespace SolventKernals {
SolvationResult evaluate_cpu(const SolvationRequest& request) {
  using namespace libsolvent;
  const auto& p = request.parallel;
  if (p.backend != ParallelBackend::Auto && p.backend != ParallelBackend::Serial)
    throw std::invalid_argument("evaluate_cpu accepts only the Auto or Serial backend");
  if ((p.accelerator != Accelerator::Auto && p.accelerator != Accelerator::CPU) ||
      p.device_id != -1 || (p.threads_per_rank != -1 && p.threads_per_rank != 1))
    throw std::invalid_argument("evaluate_cpu runs on one CPU thread without a device; "
                                "use evaluate with host-initialized Kokkos for parallel execution");
  if (p.rank != 0 || p.world_size != 1 || p.halo_transport != HaloTransport::Auto ||
      p.continuum_rank_weight != 1.0 || p.smd_cds_rank_weight != 1.0 ||
      p.smd_cds_partition != SmdCdsPartition::UniformAtoms)
    throw std::invalid_argument("evaluate_cpu needs one complete local request without partition or transport settings");

  // Pin Auto to Serial even inside a GPU/OpenMP host. An explicit Serial
  // request, including one carrying a large solvent response, needs no copy.
  if (p.backend == ParallelBackend::Serial) return libsolvent::solve(request);
  auto local = request;
  local.parallel.backend = ParallelBackend::Serial;
  return libsolvent::solve(local);
}

SolvationResult solvate_cpu(const Molecule& molecule, const std::string& solvent,
                            ModelKind model, DerivativeLevel derivatives) {
  if (model == ModelKind::RISM3D)
    throw std::invalid_argument("3D-RISM requires solvent sites and a matching bulk response; "
                                "supply them in a SolvationRequest to evaluate_cpu");
  SolvationRequest request;
  request.molecule = molecule;
  request.solvent = libsolvent::solvent_parameters(solvent);
  request.model = model;
  request.derivatives = derivatives;
  request.parallel.backend = libsolvent::ParallelBackend::Serial;
  return evaluate_cpu(request);
}
} // namespace SolventKernals
