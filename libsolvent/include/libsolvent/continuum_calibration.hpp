#pragma once

#include "types.hpp"
#include <cstddef>
#include <string>
#include <vector>

namespace libsolvent {

struct ContinuumCalibrationOptions {
  // All ranks sample the same contiguous boundary rows. The actual count is
  // clamped to the available global columns, independently of owned rows.
  std::size_t sample_rows{128};
  std::size_t warmup{2};
  std::size_t repeats{5};
  // Target local compute duration per sample. The batch may adapt separately
  // on each rank, up to this iteration limit, without communication in a batch.
  double minimum_seconds{0.02};
  std::size_t max_iterations_per_sample{1048576};
};

struct ContinuumCapacityCalibration {
  bool measured{false};
  std::size_t columns{0};
  std::size_t sample_rows{0};
  std::size_t sample_begin{0};
  std::size_t operators_per_iteration{0};
  double local_weight{1.0};
  // Full public-call duration, including validation, geometry, upload and MPI.
  // This is separate from the local timed operator samples in rank_seconds.
  double wall_seconds{0.0};
  std::vector<double> rank_rows_per_second;
  std::vector<double> rank_seconds;
  // Measured capacities normalized by the largest rank rate, with max == 1.
  std::vector<double> rank_weights;
  std::vector<std::size_t> rank_batch_iterations;
  // Operator sequence, e.g. S+M+MT or S+ST+M+MT, without CSV separators.
  std::string operators;
};

// Measure the actual HardSphere/SWIG MatrixFree boundary operator on fixed
// full input and the same probe rows on each rank. Geometry/operator preparation,
// allocations, warmup and MPI communication are excluded from rank_seconds;
// Kokkos samples include completion fences. No energy or derivatives are solved.
// The request must use IEFPCM/COSMO/SMD and continuum_rank_weight == 1. Serial,
// Kokkos, MPI and Auto follow solve()'s backend rules.
// MPI/Auto-with-active-MPI callers invoke this collectively on MPI_COMM_WORLD,
// providing identical requests/options, except rank-local placement/thread data.
// The request is not modified. The caller may apply local_weight to a subsequent
// solve; that solve has its own geometry/operator preparation lifecycle.
// Nonempty measurements return finite positive capacities. An empty boundary
// returns measured == false, zero rates and unit weights instead of a fabricated
// throughput. This is a compute-capacity estimate for this geometry/probe budget;
// communication, gradient/CDS cost and end-to-end scaling require separate timing.
ContinuumCapacityCalibration calibrate_continuum_boundary_capacity(
    const SolvationRequest& request, const ContinuumCalibrationOptions& options = {});

} // namespace libsolvent
