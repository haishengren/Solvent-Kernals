#pragma once
#include "types.hpp"
#include <cstddef>
#include <string>
#include <vector>
namespace libsolvent {
// Coordinates refer to sample centers, rather than outer cell faces.
struct RismGridDomain {
  std::size_t points{0};
  double spacing{0.0};
  Vec3 center{}, first_point{}, last_point{};
};

// A backend-neutral description of the dataflow used by a RISM request. The
// plan is deliberately metadata only: it lets a task runtime
// construct dependencies without making the physical solver depend on that
// runtime. This is an iteration template, not a complete executable schedule:
// initialization, mixing/backedges and convergence control are implicit. OZ
// FFT nodes describe the response algebra, including CPU reference DFT/maps.
// RismOzStageProgram exposes actual backend operations with a fused Response.
// `retained_bytes` is a phase-local estimate, not peak RSS.
enum class RismPhaseKind {
  Potential,
  ForwardTransform,
  ResponseProduct,
  InverseTransform,
  ReferenceResponse,
  Closure,
  Thermodynamics,
  Gradient,
  Export
};

struct RismPhaseNode {
  RismPhaseKind kind{RismPhaseKind::Potential};
  std::string name;
  std::vector<std::size_t> dependencies;
  std::size_t parallel_work_items{0};
  std::size_t retained_bytes{0};
  bool device_resident{false};
};

struct RismPhaseGraph {
  std::vector<RismPhaseNode> nodes;
  bool iterative{true};
  bool distributed{false};
  bool frequency_domain{false};
  std::size_t global_cells{0};
  std::size_t local_cells{0};
  // Maximum single-phase retained estimate. It excludes overlap buffers and
  // allocator/RSS effects; schedulers should treat it as a lower-bound hint.
  std::size_t estimated_peak_retained_bytes{0};
};

// Parameters for the backend-neutral single-site reference functional.  The
// staged task adapter uses these values to execute physical phase kernels,
// while other task runtimes can call the same kernels without depending on
// task runtime headers or runtime state.
struct RismReferencePhaseParameters {
  std::size_t grid_points{8};
  double grid_spacing{0.5};
  double bulk_density{1.0};
  double site_charge{1.0};
  double correlation_length{1.5};
  // Same dimensionless reference-functional electrostatic penalty as
  // SolvationRequest::rism_reference_electrostatic_scale. Keeping it explicit
  // prevents a staged task from silently using a different closure.
  double electrostatic_scale{0.02};
  double mixing{0.5};
  double convergence{1.0e-8};
  std::size_t max_iterations{200};
  RismClosure closure{RismClosure::KH};
  Vec3 grid_center{};
};

struct RismReferenceClosureResult {
  std::size_t iterations{0};
  double residual{0.0};
  bool converged{false};
};

std::size_t rism_reference_grid_cells(
    const RismReferencePhaseParameters &parameters);
void rism_reference_potential(
    const RismReferencePhaseParameters &parameters,
    const std::vector<Vec3> &source_positions,
    const std::vector<double> &source_charges, std::vector<double> &potential);
void rism_reference_response(
    const RismReferencePhaseParameters &parameters,
    const std::vector<double> &density, std::vector<double> &response);
RismReferenceClosureResult rism_reference_closure(
    const RismReferencePhaseParameters &parameters,
    const std::vector<double> &potential, std::vector<double> &density,
    std::vector<double> &response);
double rism_reference_thermodynamics(
    const RismReferencePhaseParameters &parameters,
    const std::vector<double> &density);

// Describe the phase dependencies and storage estimates for a valid RISM
// request. This does not allocate arrays or launch work.
RismPhaseGraph describe_rism_phase_graph(const SolvationRequest &request);
// Validate a phase graph before a task runtime maps its nodes to logical
// regions. Dependencies must point to earlier nodes and may not self-cycle.
void validate_rism_phase_graph(const RismPhaseGraph &graph);
RismGridDomain rism_grid_domain(const SolvationRequest &request);
// Prepare a cubic domain enclosing atom/LJ centers and nonzero electrostatic
// sources plus a caller-supplied padding. Chooses a 2/3/5-smooth FFT dimension.
// Changing N requires radial susceptibility or loading response afterward;
// a supplied complete or rank-local real-space susceptibility cannot be
// resized by this function.
// Mutation occurs only after the full domain is prepared successfully.
RismGridDomain configure_rism_grid(SolvationRequest &request, double padding,
                                   std::size_t minimum_points = 4);
// Collective on MPI_COMM_WORLD: root resolves rounding/dimension once, then
// broadcasts typed parameters. Minimum size also covers MPI world size.
RismGridDomain configure_rism_grid_mpi(SolvationRequest &request,
                                       double padding,
                                       std::size_t minimum_points = 4,
                                       int root = 0);

// Validate shape and site-count constraints shared by solve() and the direct
// RISM entry points. Backend-specific checks (for example MPI availability)
// remain in the corresponding backend adapter.
void validate_rism_request(const SolvationRequest &request);
SolvationResult solve_rism3d(const SolvationRequest &request);
// Bulk-response OZ equation with KH/HNC free energy. Called by solve_rism3d
// for rism_equation=OrnsteinZernike; accepts explicit complete susceptibility.
SolvationResult solve_rism3d_oz(const SolvationRequest &request);
// Distributed entry point. The caller must call MPI_Init first; the request
// may select the host reference path or an initialized Kokkos MPI path.
SolvationResult solve_rism3d_mpi(const SolvationRequest &request);

// Internal bridge used by the MPI adapter after it reconstructs the global
// site-major density from rank-local z-slabs. The public solve() entry point
// calls the same adjoint implementation directly for reference-functional
// paths. OZ requests use the converged-density solvent-force expression.
std::vector<Vec3>
rism_analytic_gradient_from_density(const SolvationRequest &request,
                                    const std::vector<double> &density,
                                    std::size_t site_count);
} // namespace libsolvent
