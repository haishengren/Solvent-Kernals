#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace libsolvent {

enum class ParallelBackend { Auto, Serial, Kokkos, MPI };
enum class Accelerator { Auto, CPU, CUDA, HIP, SYCL };
// Legacy transport/partition fields are retained for source compatibility.
// This library evaluates complete local requests; it does not provide MPI.
enum class HaloTransport { Auto, HostStaged, DeviceDirect };

enum class SmdCdsPartition { UniformAtoms, CapacityWeightedCost };

struct ParallelOptions {
  ParallelBackend backend{ParallelBackend::Auto};
  // Auto follows the configured Kokkos default execution space. Explicit
  // CUDA/HIP/SYCL values must match that space; CPU rejects device-only
  // defaults instead of silently changing the requested execution target.
  Accelerator accelerator{Accelerator::Auto};
  HaloTransport halo_transport{HaloTransport::Auto};
  // Total work-item budget for an RISM spatial tile, clamped to the selected
  // execution-space limit. This is not the length of every spatial axis.
  std::size_t tile_size{128};
  bool deterministic{false};
  // Enable local FFT convolution (required for the Kokkos OZ solver).
  bool distributed_fft{true};
  // -1 follows the host's selected Kokkos device.
  int device_id{-1};
  // Legacy spelling: the local host thread budget, not an MPI rank count.
  // -1 inherits the application's Kokkos setting; a positive value is
  // checked against an already initialized OpenMP execution space.
  int threads_per_rank{-1};
  // Legacy partition controls. evaluate() requires the full local domain:
  // rank zero, size one, unit weights and UniformAtoms.
  int rank{0};
  int world_size{1};
  double continuum_rank_weight{1.0};
  // Optional local MatrixFree operator timings.
  bool record_continuum_timings{false};
  SmdCdsPartition smd_cds_partition{SmdCdsPartition::UniformAtoms};
  double smd_cds_rank_weight{1.0}; // finite nonnegative; UniformAtoms requires 1
};

// MatrixFree operator times (seconds); excludes other solver phases. Legacy
// MPI communication counters are zero in a local calculation.
struct ContinuumTimings {
  double operator_compute_seconds{0.0};
  double gather_prepare_seconds{0.0};
  double gather_mpi_seconds{0.0};
  double gather_complete_seconds{0.0};
  double status_mpi_seconds{0.0};
  double reduction_mpi_seconds{0.0};
  double broadcast_mpi_seconds{0.0};
  std::size_t operator_applications{0};
  std::size_t vector_gathers{0};
  bool enabled{false};
};

// Rank-local execution diagnostics for parameterized density-independent CDS
// in MatrixFree/SWIG/Dense continuum outputs. This is the base geometry only,
// not an accumulation of Hessian displacement solves. Capacity is the chosen
// host budget, not a claim that all threads were busy. Geometry costs are a
// scheduling proxy; they are not timing measurements or MPI capacity weights.
struct SmdCdsExecution {
  bool recorded{false};
  std::string execution_space{"not-recorded"};
  std::size_t host_thread_capacity{0};
  std::size_t owner_begin{0};
  std::size_t owner_count{0};
  std::size_t owner_jobs{0};
  double estimated_work{0.0};
  double minimum_job_estimated_work{0.0};
  double maximum_job_estimated_work{0.0};
  SmdCdsPartition partition{SmdCdsPartition::UniformAtoms};
  double rank_weight{1.0};
  // Only MPI rank 0 records the canonical full cost vector in weighted mode.
  // Other ranks and UniformAtoms retain an empty vector. These are scheduling
  // proxies from the base geometry, not measured work or physical quantities.
  std::vector<double> partition_owner_costs;
};

// The initialized Kokkos execution/memory space and local host/device limits.
// Local kernels do not probe cluster resources or communicators.
struct ParallelCapabilities {
  bool kokkos_compiled{false};
  bool kokkos_initialized{false};
  bool kokkos_kernels_compiled{false};
  bool kokkos_fft_compiled{false};
  bool distributed_fft_compiled{false};
  bool mpi_compiled{false};
  bool mpi_initialized{false};
  std::string execution_space{"Serial"};
  std::string host_execution_space{"Serial"};
  std::string memory_space{"HostSpace"};
  // Actual concurrency of the initialized Kokkos DefaultHostExecutionSpace,
  // as reported by Kokkos::num_threads(). A Serial host space reports one;
  // accelerator count and device id describe the device side separately.
  int host_thread_count{1};
  int device_count{0};
  // Zero-based visible-device index selected by Kokkos; -1 for host-only
  // execution spaces or before Kokkos initialization.
  int device_id{-1};
  // Compatibility diagnostics; no communicator or node-local rank is queried.
  int mpi_rank{0};
  int mpi_world_size{1};
  int mpi_local_rank{-1};
};

// The host application owns the process-wide runtime. These functions are no-ops
// in a serial build, and an explicit ParallelBackend::Serial request also keeps
// a GPU-enabled build on the host reference path without initializing Kokkos.
// They do not finalize a runtime initialized by the caller.
void initialize_parallel();
void initialize_parallel(const ParallelOptions& options);
void finalize_parallel();
// Fail fast for an explicitly requested execution backend. Auto may fall
// back to the portable reference path; explicit Kokkos and MPI requests may
// not be silently remapped. Task orchestration is owned by the host task layer.
void validate_parallel_backend(const ParallelOptions& options);
bool kokkos_runtime_initialized();
bool use_kokkos(const ParallelOptions& options);
// Legacy capability queries; both are false in the local kernel library.
bool mpi_runtime_initialized();
bool use_device_direct_mpi(const ParallelOptions& options);
ParallelCapabilities parallel_capabilities();
// Parse a host/CLI accelerator name (auto, cpu, cuda, hip, sycl).
// Unknown names throw std::invalid_argument.
Accelerator accelerator_from_string(const std::string& value);

} // namespace libsolvent
