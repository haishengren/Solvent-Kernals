#pragma once
#include "libsolvent/smd_cds_calibration.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace libsolvent::examples {

inline const char* smd_cds_partition_name(SmdCdsPartition partition) {
  switch (partition) {
    case SmdCdsPartition::UniformAtoms: return "uniform-atoms";
    case SmdCdsPartition::CapacityWeightedCost: return "capacity-weighted-cost";
  }
  throw std::invalid_argument("unknown SMD CDS partition mode");
}

namespace smd_cds_detail {
template<class Value>
inline void rank_record(std::ostringstream& output, const char* field,
                        const std::vector<Value>& values) {
  output << ", smd-cds-calibration-" << field << '=';
  for (std::size_t rank = 0; rank < values.size(); ++rank) {
    if (rank) output << ';';
    output << values[rank];
  }
}
} // namespace smd_cds_detail

// The typed API already returns every rank's measurements. This helper only
// validates and serializes them; callers keep it outside their solve timer.
inline std::string smd_cds_calibration_record(
    const SmdCdsCapacityCalibration& calibration,
    const SmdCdsCalibrationOptions& options) {
  if (options.sample_owners == 0 || options.repeats == 0 ||
      options.max_iterations_per_sample == 0 ||
      !std::isfinite(options.minimum_seconds) || options.minimum_seconds <= 0.0)
    throw std::invalid_argument("invalid SMD CDS calibration controls");
  if (!calibration.measured || calibration.atoms == 0 ||
      calibration.sample_owners != std::min(options.sample_owners, calibration.atoms) ||
      calibration.sample_begin > calibration.atoms ||
      calibration.sample_owners > calibration.atoms-calibration.sample_begin ||
      !std::isfinite(calibration.wall_seconds) || calibration.wall_seconds <= 0.0)
    throw std::runtime_error("invalid SMD CDS calibration measurement or owner range");

  const char* derivatives = nullptr;
  switch (calibration.requested_derivatives) {
    case DerivativeLevel::Energy: derivatives = "energy"; break;
    case DerivativeLevel::Gradient: derivatives = "gradient"; break;
    case DerivativeLevel::Hessian: derivatives = "hessian"; break;
    default: throw std::runtime_error("invalid SMD CDS calibration derivative level");
  }
  if (calibration.with_gradient !=
      (calibration.requested_derivatives != DerivativeLevel::Energy))
    throw std::runtime_error("SMD CDS calibration output mode disagrees with requested derivatives");

  const auto ranks = calibration.rank_owners_per_second.size();
  if (ranks == 0 || calibration.rank_seconds.size() != ranks ||
      calibration.rank_weights.size() != ranks ||
      calibration.rank_batch_iterations.size() != ranks ||
      calibration.rank_host_thread_capacity.size() != ranks ||
      calibration.rank_owner_jobs.size() != ranks ||
      calibration.rank_execution_spaces.size() != ranks)
    throw std::runtime_error("SMD CDS calibration rank vectors have inconsistent lengths");
  if (!std::isfinite(calibration.local_weight) || calibration.local_weight <= 0.0 ||
      calibration.local_weight > 1.0 ||
      std::find(calibration.rank_weights.begin(), calibration.rank_weights.end(),
                calibration.local_weight) == calibration.rank_weights.end())
    throw std::runtime_error("invalid SMD CDS calibration local weight");

  for (std::size_t rank = 0; rank < ranks; ++rank) {
    const auto& space = calibration.rank_execution_spaces[rank];
    if (space.empty() || space == "not-recorded" ||
        space.find_first_of(",;\r\n") != std::string::npos ||
        space.find('\0') != std::string::npos)
      throw std::runtime_error("invalid SMD CDS calibration execution space");
    const double rate = calibration.rank_owners_per_second[rank];
    const double seconds = calibration.rank_seconds[rank];
    const double weight = calibration.rank_weights[rank];
    const auto batch = calibration.rank_batch_iterations[rank];
    const auto capacity = calibration.rank_host_thread_capacity[rank];
    if (!std::isfinite(rate) || rate <= 0.0 ||
        !std::isfinite(seconds) || seconds <= 0.0 ||
        !std::isfinite(weight) || weight <= 0.0 || weight > 1.0 ||
        batch == 0 || batch > options.max_iterations_per_sample ||
        (seconds < options.minimum_seconds && batch != options.max_iterations_per_sample) ||
        capacity == 0 || calibration.rank_owner_jobs[rank] !=
            std::min(capacity, calibration.sample_owners))
      throw std::runtime_error("invalid SMD CDS calibration rank measurement");
  }
  if (*std::max_element(calibration.rank_weights.begin(), calibration.rank_weights.end()) != 1.0)
    throw std::runtime_error("SMD CDS calibration weights must be normalized to a maximum of one");

  std::ostringstream output;
  output.exceptions(std::ios::badbit | std::ios::failbit);
  output << std::boolalpha
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << ", smd-cds-calibration-enabled=true"
         << ", smd-cds-calibration-measured=" << calibration.measured
         << ", smd-cds-calibration-scope=exact-local-cds-call-capacity-v1"
         << ", smd-cds-calibration-outside-solve-timer=true"
         << ", smd-cds-calibration-preparation-included=true"
         << ", smd-cds-calibration-allocations-included=true"
         << ", smd-cds-calibration-mpi-excluded=true"
         << ", smd-cds-calibration-warmup-excluded=true"
         << ", smd-cds-calibration-hessian-displacements-included=false"
         << ", smd-cds-calibration-requested-derivatives=" << derivatives
         << ", smd-cds-calibration-outputs="
         << (calibration.with_gradient ? "energy+gradient" : "energy")
         << ", smd-cds-calibration-atoms=" << calibration.atoms
         << ", smd-cds-calibration-sample-begin=" << calibration.sample_begin
         << ", smd-cds-calibration-sample-owners=" << calibration.sample_owners
         << ", smd-cds-calibration-owners-requested=" << options.sample_owners
         << ", smd-cds-calibration-warmup=" << options.warmup
         << ", smd-cds-calibration-repeats=" << options.repeats
         << ", smd-cds-calibration-min-seconds=" << options.minimum_seconds
         << ", smd-cds-calibration-max-batch-iterations=" << options.max_iterations_per_sample
         << ", smd-cds-calibration-wall-s=" << calibration.wall_seconds
         << ", smd-cds-calibration-local-weight=" << calibration.local_weight;
  smd_cds_detail::rank_record(output, "rank-owners-per-second", calibration.rank_owners_per_second);
  smd_cds_detail::rank_record(output, "rank-seconds", calibration.rank_seconds);
  smd_cds_detail::rank_record(output, "rank-weights", calibration.rank_weights);
  smd_cds_detail::rank_record(output, "rank-batch-iterations", calibration.rank_batch_iterations);
  smd_cds_detail::rank_record(output, "rank-host-thread-capacity", calibration.rank_host_thread_capacity);
  smd_cds_detail::rank_record(output, "rank-owner-jobs", calibration.rank_owner_jobs);
  smd_cds_detail::rank_record(output, "rank-execution-spaces", calibration.rank_execution_spaces);
  return output.str();
}

} // namespace libsolvent::examples
