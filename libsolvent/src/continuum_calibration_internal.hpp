#pragma once
#include "libsolvent/continuum_calibration.hpp"
#include "continuum_krylov.hpp"
#include <atomic>
#include <chrono>

// The CPU row body is shared by production and calibration. Prevent the
// optimizer from hoisting repeated fixed-input calls out of timed batches.
#if defined(_MSC_VER)
#define LIBSOLVENT_BOUNDARY_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define LIBSOLVENT_BOUNDARY_NOINLINE __attribute__((noinline))
#else
#define LIBSOLVENT_BOUNDARY_NOINLINE
#endif

namespace libsolvent::detail {
ContinuumCapacityCalibration calibrate_hard_sphere_boundary_capacity(
    const SolvationRequest&, const ContinuumCalibrationOptions&);
ContinuumCapacityCalibration calibrate_swig_boundary_capacity(
    const SolvationRequest&, const ContinuumCalibrationOptions&);

// All allocations/status exchanges and the final rates exchange are outside
// the timed local batches. Compute must not enter MPI or allocate buffers.
template<class Compute>
ContinuumCapacityCalibration measure_boundary_capacity(const BoundaryDistribution& d,
    const ContinuumCalibrationOptions& options, RangeTile rows,
    std::size_t operators, const char* names, Compute&& compute) {
  ContinuumCapacityCalibration result;
  result.columns = d.global_size(); result.sample_rows = rows.count;
  result.sample_begin = rows.begin; result.operators_per_iteration = operators;
  std::vector<std::pair<double, std::pair<double, std::size_t>>> samples;
  std::vector<unsigned long long> iterations;
  d.phase("boundary calibration diagnostics allocation failed on a rank", [&] {
    result.operators = names;
    result.rank_rows_per_second.resize(d.world()); result.rank_seconds.resize(d.world());
    result.rank_weights.assign(d.world(), 1.0); result.rank_batch_iterations.resize(d.world());
    iterations.resize(d.world()); samples.resize(options.repeats);
  });
  if (rows.count == 0) return result; // no invented throughput for an empty surface
  double seconds = 0.0, rate = 0.0;
  std::size_t selected_iterations = 0;
  d.phase("boundary calibration local measurement failed on a rank", [&] {
    for (std::size_t i = 0; i < options.warmup; ++i) compute();
    std::size_t batch = 1;
    for (std::size_t sample = 0; sample < options.repeats; ++sample) {
      while (true) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < batch; ++i) {
          std::atomic_signal_fence(std::memory_order_seq_cst);
          compute();
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        const auto stop = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(stop-start).count();
        if (!std::isfinite(elapsed) || elapsed <= 0.0)
          throw std::runtime_error("boundary calibration timer is not positive and finite");
        if (elapsed >= options.minimum_seconds || batch == options.max_iterations_per_sample) {
          const double throughput = static_cast<double>(rows.count)*static_cast<double>(operators)*
              static_cast<double>(batch)/elapsed;
          if (!std::isfinite(throughput) || throughput <= 0.0)
            throw std::overflow_error("boundary calibration throughput is not positive and finite");
          samples[sample] = {throughput, {elapsed, batch}};
          break;
        }
        batch = batch > options.max_iterations_per_sample/2
            ? options.max_iterations_per_sample : 2*batch;
      }
    }
    std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) {return a.first < b.first;});
    const auto& median = samples[samples.size()/2];
    rate = median.first; seconds = median.second.first; selected_iterations = median.second.second;
  });
  const unsigned long long transmitted_iterations = selected_iterations;
#ifdef LIBSOLVENT_HAS_MPI
  if (d.world() > 1) {
    MPI_Allgather(&rate, 1, MPI_DOUBLE, result.rank_rows_per_second.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgather(&seconds, 1, MPI_DOUBLE, result.rank_seconds.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgather(&transmitted_iterations, 1, MPI_UNSIGNED_LONG_LONG,
                  iterations.data(), 1, MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);
  } else
#endif
  {
    result.rank_rows_per_second[0] = rate; result.rank_seconds[0] = seconds;
    iterations[0] = transmitted_iterations;
  }
  d.phase("boundary calibration capacity normalization failed on a rank", [&] {
    const double largest = *std::max_element(result.rank_rows_per_second.begin(), result.rank_rows_per_second.end());
    for (int rank = 0; rank < d.world(); ++rank) {
      const double value = result.rank_rows_per_second[rank];
      const double elapsed = result.rank_seconds[rank];
      if (!std::isfinite(value) || value <= 0.0 || !std::isfinite(elapsed) || elapsed <= 0.0 ||
          iterations[rank] == 0 || iterations[rank] > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("boundary calibration received invalid diagnostics");
      result.rank_batch_iterations[rank] = static_cast<std::size_t>(iterations[rank]);
      // Root fixes normalized binary64 values for the entire communicator.
      // Different host architectures never normalize their own rank locally.
      if (d.root()) {
        result.rank_weights[rank] = value/largest;
        if (!std::isfinite(result.rank_weights[rank]) || result.rank_weights[rank] <= 0.0)
          throw std::runtime_error("boundary calibration normalized capacity is not positive");
      }
    }
  });
  d.broadcast(result.rank_weights);
  result.local_weight = result.rank_weights[d.rank()]; result.measured = true;
  return result;
}
} // namespace libsolvent::detail
