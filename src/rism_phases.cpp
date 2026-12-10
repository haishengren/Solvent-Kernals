#include "libsolvent/rism.hpp"
#include "libsolvent/validation.hpp"
#include "rism_long_range.hpp"
#include <algorithm>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent {
namespace {
std::size_t checked_product(std::initializer_list<std::size_t> values,
                            const char *what) {
  std::size_t result = 1;
  for (const std::size_t value : values) {
    if (value != 0 && result > std::numeric_limits<std::size_t>::max() / value)
      throw std::length_error(std::string("RISM phase ") + what +
                              " exceeds addressable storage");
    result *= value;
  }
  return result;
}

std::size_t phase_bytes(std::size_t elements, std::size_t element_size) {
  return checked_product({elements, element_size}, "storage");
}

std::size_t phase_bytes_sum(std::size_t first, std::size_t second) {
  if (second > std::numeric_limits<std::size_t>::max() - first)
    throw std::length_error(
        "RISM phase storage estimate exceeds addressable storage");
  return first + second;
}

std::size_t diis_history_bytes(const SolvationRequest &request,
                               std::size_t working_cells) {
  if (request.rism_iteration.acceleration != RismAcceleration::DIIS)
    return 0;
  // The CPU and device mixers retain one mapped iterate and one normalized
  // defect vector per history slot. Small Gram/control arrays are negligible
  // here and remain outside the grid estimate.
  return checked_product(
      {2, request.rism_iteration.history, working_cells, sizeof(double)},
      "DIIS history");
}

void append_node(RismPhaseGraph &graph, RismPhaseKind kind, const char *name,
                 std::initializer_list<std::size_t> dependencies,
                 std::size_t work, std::size_t bytes, bool device) {
  RismPhaseNode node;
  node.kind = kind;
  node.name = name;
  node.dependencies.assign(dependencies.begin(), dependencies.end());
  node.parallel_work_items = work;
  node.retained_bytes = bytes;
  node.device_resident = device;
  graph.nodes.push_back(std::move(node));
  graph.estimated_peak_retained_bytes =
      std::max(graph.estimated_peak_retained_bytes, bytes);
}

std::size_t phase_world_size(const SolvationRequest &request,
                             bool distributed) {
  if (!distributed)
    return 1;
#ifdef LIBSOLVENT_HAS_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized) {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) {
      int world = 1;
      MPI_Comm_size(MPI_COMM_WORLD, &world);
      if (world > 0)
        return static_cast<std::size_t>(world);
    }
  }
#endif
  return std::max<std::size_t>(request.parallel.world_size, 1);
}
} // namespace

void validate_rism_phase_graph(const RismPhaseGraph &graph) {
  if (graph.nodes.empty())
    throw std::invalid_argument(
        "RISM phase graph must contain at least one node");
  for (std::size_t index = 0; index < graph.nodes.size(); ++index) {
    const auto &node = graph.nodes[index];
    if (node.name.empty())
      throw std::invalid_argument("RISM phase graph node has no name");
    if (node.retained_bytes != 0 && node.parallel_work_items == 0)
      throw std::invalid_argument(
          "RISM phase graph node has storage but no parallel work items");
    for (const std::size_t dependency : node.dependencies) {
      if (dependency >= index)
        throw std::invalid_argument(
            "RISM phase graph dependencies must point to earlier nodes");
    }
  }
}

RismPhaseGraph describe_rism_phase_graph(const SolvationRequest &request) {
  if (request.model != ModelKind::RISM3D)
    throw std::invalid_argument("RISM phase graph requires model=RISM3D");
  validate_rism_request(request);

  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const std::size_t cells = checked_product({n, n, n}, "grid");
  const std::size_t sites =
      std::max<std::size_t>(request.solvent.rism_sites.size(), 1);
  const std::size_t site_cells = checked_product({sites, cells}, "site grid");
  const bool distributed = request.parallel.backend == ParallelBackend::MPI ||
                           (request.parallel.backend == ParallelBackend::Auto &&
                            mpi_runtime_initialized());
  const std::size_t world = phase_world_size(request, distributed);
  if (distributed && world > n)
    throw std::invalid_argument(
        "RISM phase graph requires at least one z plane per MPI rank");
  // The distributed solvers use balanced z-slabs, not a flat partition of
  // N^3 cells.  Estimate the largest rank-local slab so a scheduler does not
  // admit concurrent tasks using an underestimated working set when N is not
  // divisible by the MPI world size.
  const std::size_t local_z = n / world + (n % world != 0);
  const std::size_t local_cells =
      distributed ? checked_product({local_z, n, n}, "local z-slab") : cells;
  // Auto and MPI do not by themselves promise device residency: MPI also has
  // a CPU implementation, and Auto may select the host reference path. Only
  // an explicit Kokkos request, or an explicit accelerator on the MPI path,
  // carries a device-resident hint.
  const bool device = request.parallel.backend == ParallelBackend::Kokkos ||
                      (request.parallel.backend == ParallelBackend::MPI &&
                       request.parallel.accelerator != Accelerator::Auto &&
                       request.parallel.accelerator != Accelerator::CPU);
  const bool oz = request.rism_equation == RismEquation::OrnsteinZernike;
  const bool long_range = oz && detail::oz_long_range_enabled(request);
  const bool ionic_long_range =
      long_range &&
      request.rism_long_range_treatment == RismLongRangeTreatment::IonicSolvent;

  RismPhaseGraph graph;
  graph.distributed = distributed;
  graph.frequency_domain = oz;
  graph.global_cells = cells;
  graph.local_cells = local_cells;

  const std::size_t working_cells =
      graph.distributed
          ? checked_product({sites, local_cells}, "local site grid")
          : site_cells;
  std::size_t long_range_bytes = 0;
  if (long_range) {
    const std::size_t source_count = electrostatic_source_count(request);
    const std::size_t source_table =
        checked_product({source_count, 4, sizeof(double)},
                        "long-range source table");
    const std::size_t site_table =
        checked_product({sites, sizeof(double)}, "long-range site charges");
    // The FFT path retains one complex spectrum and one complex work field,
    // plus the real direct tail and (for ionic media) the real total tail.
    const std::size_t fields = checked_product(
        {working_cells, static_cast<std::size_t>(ionic_long_range ? 6 : 5),
         sizeof(double)},
        "long-range fields");
    long_range_bytes = phase_bytes_sum(
        phase_bytes_sum(source_table, site_table), fields);
  }
  if (oz && request.rism_apply_xvv_k0_correction) {
    long_range_bytes = phase_bytes_sum(
        long_range_bytes,
        phase_bytes(sites, sizeof(double)));
  }
  append_node(graph, RismPhaseKind::Potential, "potential", {}, working_cells,
              phase_bytes_sum(phase_bytes(working_cells, sizeof(double)),
                              long_range_bytes),
              device);
  const std::size_t potential = graph.nodes.size() - 1;

  if (oz) {
    append_node(graph, RismPhaseKind::ForwardTransform, "forward-transform",
                {potential}, working_cells,
                phase_bytes(working_cells, sizeof(double) * 2), device);
    const std::size_t forward = graph.nodes.size() - 1;
    const bool radial =
        !request.solvent.rism_radial_susceptibility.values.empty();
    const std::size_t spectrum_cells = graph.distributed ? local_cells : cells;
    const std::size_t response_elements =
        checked_product({sites, sites, spectrum_cells}, "response spectrum");
    append_node(graph, RismPhaseKind::ResponseProduct, "response-product",
                {forward},
                checked_product({sites, spectrum_cells}, "response work"),
                phase_bytes(response_elements,
                            radial ? sizeof(double) : sizeof(double) * 2),
                device);
    const std::size_t product = graph.nodes.size() - 1;
    append_node(graph, RismPhaseKind::InverseTransform, "inverse-transform",
                {product}, working_cells,
                phase_bytes(working_cells, sizeof(double) * 2), device);
    const std::size_t inverse = graph.nodes.size() - 1;
    append_node(graph, RismPhaseKind::Closure, "closure", {potential, inverse},
                working_cells,
                phase_bytes_sum(phase_bytes(working_cells, sizeof(double) * 3),
                                diis_history_bytes(request, working_cells)),
                device);
  } else {
    append_node(graph, RismPhaseKind::ReferenceResponse, "reference-response",
                {potential}, working_cells,
                phase_bytes(working_cells, sizeof(double)), device);
    const std::size_t response = graph.nodes.size() - 1;
    append_node(graph, RismPhaseKind::Closure, "closure", {response},
                working_cells,
                phase_bytes_sum(phase_bytes(working_cells, sizeof(double) * 3),
                                diis_history_bytes(request, working_cells)),
                device);
  }

  const std::size_t closure = graph.nodes.size() - 1;
  append_node(graph, RismPhaseKind::Thermodynamics, "thermodynamics", {closure},
              working_cells, phase_bytes(working_cells, sizeof(double)),
              device);
  if (request.derivatives != DerivativeLevel::Energy) {
    const std::size_t thermodynamics = graph.nodes.size() - 1;
    append_node(graph, RismPhaseKind::Gradient, "gradient", {thermodynamics},
                request.molecule.atoms.size(),
                phase_bytes(request.molecule.atoms.size(), sizeof(Vec3)),
                device);
  }
  const std::size_t export_dependency = graph.nodes.size() - 1;
  const std::size_t export_cells =
      graph.distributed ? working_cells : site_cells;
  append_node(graph, RismPhaseKind::Export, "export", {export_dependency},
              export_cells, phase_bytes(export_cells, sizeof(double)), false);
  validate_rism_phase_graph(graph);
  return graph;
}
} // namespace libsolvent
