#pragma once
#include "types.hpp"
#include <cstddef>
#include <string>
#include <vector>

namespace libsolvent {
struct SmdCdsCalibrationOptions {
  std::size_t sample_owners{128};
  std::size_t warmup{2};
  std::size_t repeats{5};
  double minimum_seconds{0.02};
  std::size_t max_iterations_per_sample{1048576};
};

struct SmdCdsCapacityCalibration {
  bool measured{false};
  std::size_t atoms{0};
  std::size_t sample_begin{0};
  std::size_t sample_owners{0};
  DerivativeLevel requested_derivatives{DerivativeLevel::Energy};
  bool with_gradient{false}; // Gradient/Hessian measure base E+G, not H displacements
  double local_weight{1.0};
  double wall_seconds{0.0}; // complete public call, including agreement/warmup/MPI
  std::vector<double> rank_owners_per_second;
  std::vector<double> rank_seconds;
  std::vector<double> rank_weights; // root-normalized measured rate / maximum rate
  std::vector<std::size_t> rank_batch_iterations;
  std::vector<std::size_t> rank_host_thread_capacity;
  std::vector<std::size_t> rank_owner_jobs;
  std::vector<std::string> rank_execution_spaces;
};

// Same centered owner probe and full molecular geometry on every rank. Each
// iteration executes the actual local exact CDS body: coefficients, prepared
// geometry, exposed arcs, COT/shape response (when requested), private merge,
// allocations and finite checks. Warmup and MPI are outside rank_seconds;
// host worker creation/join and Kokkos host completion are inside. No boundary
// electrostatics are solved. There is no cross-call geometry/allocation cache.
// Requires SMD, parameterized density-independent CDS, UniformAtoms and unit
// CDS weight. Serial/Kokkos/Auto follow solve backend rules. MPI callers invoke
// collectively with identical request/options except local thread/placement
// data. Hessian requests measure one base-geometry E+G body, not a full Hessian.
// The request is unchanged. For a later weighted MPI solve the caller selects
// CapacityWeightedCost and applies local_weight. The probe rate is an estimate
// for this geometry, owner count and output mode; fixed preparation overhead,
// indivisible owners, communication and other geometry/COT costs limit scaling.
SmdCdsCapacityCalibration calibrate_smd_cds_capacity(
    const SolvationRequest&, const SmdCdsCalibrationOptions& = {});
} // namespace libsolvent
