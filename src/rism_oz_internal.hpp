#pragma once
#include "libsolvent/rism.hpp"
#include "libsolvent/rism_oz_stages.hpp"
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent::detail {
void agree_oz_request_before_validation(const SolvationRequest &request);

// The MPI adapter performs the OZ preflight before local validation.  Keep a
// request-local marker while it calls the public OZ entry point so that the
// latter does not repeat the same startup collectives.
inline thread_local bool oz_request_agreed = false;

class OzAgreementScope final {
  bool previous_;

public:
  explicit OzAgreementScope(bool agreed) : previous_(oz_request_agreed) {
    oz_request_agreed = agreed;
  }
  ~OzAgreementScope() { oz_request_agreed = previous_; }
};

struct OzCorrelations {
  std::vector<double> c, h;
  std::size_t iterations{0};
  double residual{std::numeric_limits<double>::infinity()};
  std::size_t acceleration_steps{0}, history_restarts{0};
  std::size_t response_spectrum_bytes{0};
  std::size_t z_begin{0}, z_extent{0};
  bool distributed{false};
  RismLongRangePath long_range_path{RismLongRangePath::Disabled};
  // FFT backends evaluate thermodynamics/forces before exporting grid fields.
  // Values are rank-local until the common result layer reduces them.
  bool device_physics{false};
  double local_energy{0.0};
  // The finite-box k=0 functional contributes -kT*sum(rho*c*dhuvk0/dQ).
  // This rank-local constant is added to every electrostatic feedback query
  // after a global sum, separately from the Coulomb density sample.
  double local_k0_reaction_shift{0.0};
  std::vector<double> density;
  // Sampling already sums the local slabs across ranks.
  std::vector<double> reaction_potential;
  std::vector<Vec3> local_gradient;
};

// Private to one public OZ request. Solvent/grid/parallel controls stay fixed;
// only atom positions and the requested derivative level change for Hessians.
// No cross-request or process-global cache can retain stale input data.
enum class OzStencilPoint { Center, Plus, Minus };
class OzCorrelationWorkspace {
protected:
  OzCorrelations result_;

public:
  // A single full Hessian owns the stencil; separate requests never share seeds.
  OzStencilPoint stencil_point{OzStencilPoint::Center};
  std::size_t stencil_stride{1};
  double inverse_displacement_cells{1.0};
  bool projection_used{false};
  virtual ~OzCorrelationWorkspace() = default;
  virtual void prepare(const SolvationRequest &request) = 0;
  virtual void response(const SolvationRequest &request) = 0;
  virtual void closure(const SolvationRequest &request) = 0;
  virtual void mix(const SolvationRequest &request) = 0;
  virtual OzCorrelations finalize(const SolvationRequest &request,
                                  bool export_fields) = 0;
  virtual RismOzResponsePath response_path() const = 0;
  // Apply only the homogeneous susceptibility; pointers belong to the chosen
  // workspace's memory space. No geometry-dependent affine terms or closure.
  virtual void apply_chi(double*, double*) {
    throw std::logic_error("linear response requires a rank-local OZ workspace");
  }

  // Return a host snapshot of the resident fields at the current stage. CPU
  // workspaces can copy their public result directly; device workspaces
  // override this to fence and mirror-copy their resident arrays. This keeps
  // task-runtime adapters from observing stale or empty device state.
  virtual RismOzStageData snapshot() const {
    RismOzStageData data;
    data.direct_correlation = result_.c;
    data.total_correlation = result_.h;
    data.density = result_.density;
    data.iterations = result_.iterations;
    data.residual = result_.residual;
    data.converged = result_.residual <= 0.0;
    return data;
  }
  virtual const std::vector<double> *prepared_host_potential() const {
    return nullptr;
  }
  const OzCorrelations &current() const { return result_; }
  void iteration_count(std::size_t count) { result_.iterations = count; }
  virtual void seed_unsplit_direct(const std::vector<double>&) {
    throw std::logic_error("charge continuation requires a local OZ workspace");
  }
  OzCorrelations solve(const SolvationRequest &request, bool export_fields,
                       const std::vector<double>* seed = nullptr) {
    iterate(request, seed);
    return finalize(request, export_fields);
  }
  // Keep potential and correlation buffers intact for a multilevel cycle.
  void iterate(const SolvationRequest &request,
               const std::vector<double>* seed = nullptr) {
    prepare(request);
    if(seed) seed_unsplit_direct(*seed);
    for (std::size_t iteration = 0; iteration < request.max_iterations;
         ++iteration) {
      response(request);
      closure(request);
      result_.iterations = iteration + 1;
      if (result_.residual <= request.convergence_threshold)
        break;
      mix(request);
    }
    if (result_.residual > request.convergence_threshold) {
      response(request);
      closure(request); // Final unmixed equation defect after the last mix.
    }
  }
};

// Full finite-box solute/site potential in the same ordering as OZ correlations.
std::vector<double> oz_host_potential(const SolvationRequest&, std::size_t cells);

// Internal fixed-grid charge continuation; caller keeps the susceptibility,
// grid and site model identical. The seed is the full unsplit direct field.
SolvationResult continue_oz_charges(OzCorrelationWorkspace&, const SolvationRequest&,
                                    const std::vector<double>& seed);

// Converge once, retaining the exact susceptibility and plans for tangent actions.
std::unique_ptr<OzCorrelationWorkspace> prepare_oz_linear_response(
    const SolvationRequest&, SolvationResult& base);

std::unique_ptr<OzCorrelationWorkspace>
make_mpi_oz_workspace(const SolvationRequest &request);

inline void oz_collective_status(bool valid, bool distributed,
                                 const char *message) {
  int status = valid ? 1 : 0;
#ifdef LIBSOLVENT_HAS_MPI
  if (distributed)
    MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#else
  (void)distributed;
#endif
  if (!status)
    throw std::runtime_error(message);
}
inline double oz_global_sum(double value, bool distributed) {
#ifdef LIBSOLVENT_HAS_MPI
  if (distributed)
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#else
  (void)distributed;
#endif
  return value;
}
inline void oz_global_sum(std::vector<double> &values, bool distributed) {
#ifdef LIBSOLVENT_HAS_MPI
  if (distributed)
    for (std::size_t begin = 0; begin < values.size();) {
      const int count = static_cast<int>(
          std::min(values.size() - begin,
                   static_cast<std::size_t>(std::numeric_limits<int>::max())));
      MPI_Allreduce(MPI_IN_PLACE, values.data() + begin, count, MPI_DOUBLE,
                    MPI_SUM, MPI_COMM_WORLD);
      begin += static_cast<std::size_t>(count);
    }
#else
  (void)values;
  (void)distributed;
#endif
}
} // namespace libsolvent::detail
