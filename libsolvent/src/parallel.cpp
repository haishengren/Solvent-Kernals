#include "libsolvent/parallel.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <stdexcept>

#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace libsolvent {
namespace {
#ifdef LIBSOLVENT_HAS_KOKKOS
bool owns_kokkos_runtime = false;

void validate_initialized_kokkos_device(const ParallelOptions& options) {
  if (!Kokkos::is_initialized() || options.device_id < 0) return;
  const int visible_devices = std::max(0, Kokkos::num_devices());
  if (visible_devices == 0) {
    throw std::runtime_error(
        "ParallelOptions::device_id was provided, but the initialized Kokkos "
        "execution space exposes no devices");
  }
  if (Kokkos::device_id() != options.device_id) {
    throw std::runtime_error(
        "the initialized Kokkos runtime selected device " +
        std::to_string(Kokkos::device_id()) +
        ", but ParallelOptions::device_id requested " +
        std::to_string(options.device_id));
  }
}

void validate_initialized_kokkos_threads(const ParallelOptions& options) {
  if (!Kokkos::is_initialized() || options.threads_per_rank <= 0) return;
  const std::string host_execution_space_name =
      Kokkos::DefaultHostExecutionSpace::name();
  // The host runtime owns this budget even when the default numerical
  // execution space is a GPU. Validate the actual OpenMP host pool before
  // accepting a placement configuration supplied by its caller.
  if (host_execution_space_name.find("OpenMP") != std::string::npos &&
      Kokkos::num_threads() != options.threads_per_rank) {
    throw std::runtime_error(
        "the initialized Kokkos OpenMP host runtime uses " +
        std::to_string(Kokkos::num_threads()) +
        " threads, but ParallelOptions::threads_per_rank requested " +
        std::to_string(options.threads_per_rank));
  }
}
#endif

void validate_parallel_options(const ParallelOptions& options) {
  if (options.backend == ParallelBackend::MPI ||
      options.halo_transport == HaloTransport::DeviceDirect)
    throw std::invalid_argument(
        "SolventKernals operates locally; inter-rank communication belongs to the host");
  if (options.backend == ParallelBackend::Serial) {
    if (options.accelerator != Accelerator::Auto &&
        options.accelerator != Accelerator::CPU)
      throw std::invalid_argument("ParallelBackend::Serial accepts only accelerator=auto or cpu");
    return;
  }
  if (options.backend == ParallelBackend::Kokkos && options.deterministic) {
    throw std::invalid_argument(
        "ParallelBackend::Kokkos cannot be combined with deterministic=true; "
        "use ParallelBackend::Serial for the stable reference path");
  }
  if (options.deterministic && options.accelerator != Accelerator::Auto &&
      options.accelerator != Accelerator::CPU) {
    throw std::invalid_argument(
        "deterministic=true cannot be combined with an explicit GPU "
        "accelerator; use the Serial backend for the stable reference path");
  }
#ifndef LIBSOLVENT_HAS_KOKKOS
  if (options.backend == ParallelBackend::Kokkos) {
    throw std::runtime_error("ParallelBackend::Kokkos requires LIBSOLVENT_ENABLE_KOKKOS=ON");
  }
  if (options.accelerator != Accelerator::Auto && options.accelerator != Accelerator::CPU) {
    throw std::runtime_error("the requested accelerator is unavailable in this build");
  }
#else
  const std::string execution_space_name =
      Kokkos::DefaultExecutionSpace::name();
  const auto has_execution_space_tag = [&](const char* tag) {
    return execution_space_name.find(tag) != std::string::npos;
  };
  if (options.accelerator == Accelerator::CUDA) {
#ifndef KOKKOS_ENABLE_CUDA
    throw std::runtime_error("Accelerator::CUDA requires a Kokkos CUDA build");
#else
    if (!has_execution_space_tag("Cuda")) {
      throw std::runtime_error(
          "Accelerator::CUDA requires Kokkos::DefaultExecutionSpace to be Cuda");
    }
#endif
  }
  if (options.accelerator == Accelerator::HIP) {
#ifndef KOKKOS_ENABLE_HIP
    throw std::runtime_error("Accelerator::HIP requires a Kokkos HIP build");
#else
    if (!has_execution_space_tag("HIP")) {
      throw std::runtime_error(
          "Accelerator::HIP requires Kokkos::DefaultExecutionSpace to be HIP");
    }
#endif
  }
  if (options.accelerator == Accelerator::SYCL) {
#ifndef KOKKOS_ENABLE_SYCL
    throw std::runtime_error("Accelerator::SYCL requires a Kokkos SYCL build");
#else
    if (!has_execution_space_tag("SYCL")) {
      throw std::runtime_error(
          "Accelerator::SYCL requires Kokkos::DefaultExecutionSpace to be SYCL");
    }
#endif
  }
  if (options.accelerator == Accelerator::CPU &&
      (has_execution_space_tag("Cuda") || has_execution_space_tag("HIP") ||
       has_execution_space_tag("SYCL"))) {
    throw std::runtime_error(
        "Accelerator::CPU requires a host Kokkos DefaultExecutionSpace");
  }
#endif
}
}

void initialize_parallel() { initialize_parallel(ParallelOptions{}); }

void initialize_parallel(const ParallelOptions& options) {
  validate_parallel_options(options);
#ifdef LIBSOLVENT_HAS_KOKKOS
  if (options.backend == ParallelBackend::Serial) return;
  if (!Kokkos::is_initialized()) {
    Kokkos::InitializationSettings settings;
    if (options.device_id >= 0) settings.set_device_id(options.device_id);
    if (options.threads_per_rank > 0) settings.set_num_threads(options.threads_per_rank);
    Kokkos::initialize(settings);
    owns_kokkos_runtime = true;
  }
  // A host application may own and initialize Kokkos before entering the
  // library.  In that case device selection cannot be changed here, so fail
  // explicitly instead of silently selecting a different accelerator.
  validate_initialized_kokkos_device(options);
  validate_initialized_kokkos_threads(options);
#else
  (void)options;
#endif
}

void finalize_parallel() {
#ifdef LIBSOLVENT_HAS_KOKKOS
  if (owns_kokkos_runtime && Kokkos::is_initialized()) {
    Kokkos::finalize();
    owns_kokkos_runtime = false;
  }
#endif
}

void validate_parallel_backend(const ParallelOptions& options) {
  validate_parallel_options(options);
  if (options.smd_cds_partition != SmdCdsPartition::UniformAtoms &&
      options.smd_cds_partition != SmdCdsPartition::CapacityWeightedCost)
    throw std::invalid_argument("invalid SMD CDS partition mode");
  if (!std::isfinite(options.smd_cds_rank_weight) || options.smd_cds_rank_weight < 0.0)
    throw std::invalid_argument("smd_cds_rank_weight must be finite and non-negative");
  if (options.smd_cds_partition == SmdCdsPartition::UniformAtoms && options.smd_cds_rank_weight != 1.0)
    throw std::invalid_argument("UniformAtoms requires smd_cds_rank_weight == 1");
  if (!std::isfinite(options.continuum_rank_weight) ||
      options.continuum_rank_weight < 0.0)
    throw std::invalid_argument(
        "continuum_rank_weight must be finite and non-negative");
#ifdef LIBSOLVENT_HAS_KOKKOS
  const bool explicit_device_accelerator =
      options.accelerator != Accelerator::Auto &&
      options.accelerator != Accelerator::CPU;
  if (explicit_device_accelerator && !Kokkos::is_initialized()) {
    throw std::runtime_error(
        "an explicit GPU accelerator requires an initialized host Kokkos runtime");
  }
  if (options.backend == ParallelBackend::Kokkos && !Kokkos::is_initialized()) {
    throw std::runtime_error(
        "ParallelBackend::Kokkos requires initialize_parallel() before solve()");
  }
  if (options.backend != ParallelBackend::Serial && Kokkos::is_initialized()) {
    validate_initialized_kokkos_device(options);
    validate_initialized_kokkos_threads(options);
  }
#endif
}

bool kokkos_runtime_initialized() {
#ifdef LIBSOLVENT_HAS_KOKKOS
  return Kokkos::is_initialized();
#else
  return false;
#endif
}

bool use_kokkos(const ParallelOptions& options) {
#ifdef LIBSOLVENT_HAS_KOKKOS
  // Kokkos reductions are intentionally allowed to choose the fastest
  // execution order by default.  A caller that needs bitwise-stable reference
  // values can request the host path explicitly with deterministic=true.
  return Kokkos::is_initialized() && options.backend != ParallelBackend::Serial &&
         !options.deterministic;
#else
  (void)options;
  return false;
#endif
}

// Retained compatibility queries. A host's communicator never controls
// dispatch inside the local kernel library.
bool mpi_runtime_initialized() { return false; }
bool use_device_direct_mpi(const ParallelOptions&) { return false; }

ParallelCapabilities parallel_capabilities() {
  ParallelCapabilities capabilities;
#ifdef LIBSOLVENT_HAS_KOKKOS
  capabilities.kokkos_compiled = true;
  capabilities.kokkos_initialized = Kokkos::is_initialized();
  if (capabilities.kokkos_initialized) {
    capabilities.execution_space = Kokkos::DefaultExecutionSpace::name();
    capabilities.host_execution_space = Kokkos::DefaultHostExecutionSpace::name();
    capabilities.memory_space =
        Kokkos::DefaultExecutionSpace::memory_space::name();
    capabilities.host_thread_count = std::max(1, Kokkos::num_threads());
    capabilities.device_count = std::max(0, Kokkos::num_devices());
    capabilities.device_id = Kokkos::device_id();
  }
#endif
#ifdef LIBSOLVENT_HAS_KOKKOS_KERNELS
  capabilities.kokkos_kernels_compiled = true;
#endif
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
  capabilities.kokkos_fft_compiled = true;
#endif
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED
  capabilities.distributed_fft_compiled = true;
#endif
  return capabilities;
}

Accelerator accelerator_from_string(const std::string& value) {
  std::string normalized;
  normalized.reserve(value.size());
  for (const unsigned char character : value) {
    if (!std::isspace(character))
      normalized.push_back(static_cast<char>(std::tolower(character)));
  }
  if (normalized == "auto") return Accelerator::Auto;
  if (normalized == "cpu" || normalized == "host") return Accelerator::CPU;
  if (normalized == "cuda" || normalized == "nvidia") return Accelerator::CUDA;
  if (normalized == "hip" || normalized == "rocm" || normalized == "amd")
    return Accelerator::HIP;
  if (normalized == "sycl" || normalized == "intel") return Accelerator::SYCL;
  throw std::invalid_argument(
      "unknown accelerator '" + value + "'; expected auto, cpu, cuda, hip, or sycl");
}
} // namespace libsolvent
