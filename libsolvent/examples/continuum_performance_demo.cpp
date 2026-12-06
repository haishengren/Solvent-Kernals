#include "libsolvent/libsolvent.hpp"
#include "continuum_example_molecule.hpp"
#include "smd_cds_example.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace {
std::size_t parse_unsigned_count(const std::string& text) {
  const auto first = text.find_first_not_of(" \t\r\n\f\v");
  if (first == std::string::npos || text[first] == '-')
    throw std::invalid_argument("requires a nonnegative integer");
  std::size_t consumed = 0;
  const auto value = std::stoull(text, &consumed);
  if (consumed != text.size())
    throw std::invalid_argument("integer has trailing characters");
  if (value > std::numeric_limits<std::size_t>::max())
    throw std::out_of_range("integer exceeds the size range");
  return static_cast<std::size_t>(value);
}

int parse_integer(const std::string& text) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size())
    throw std::invalid_argument("integer has trailing characters");
  return value;
}

double parse_finite_double(const std::string& text) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value))
    throw std::invalid_argument("requires a finite number without trailing characters");
  return value;
}

std::size_t peak_rss_bytes() {
#if defined(__unix__) || defined(__APPLE__)
  struct rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
    return static_cast<std::size_t>(usage.ru_maxrss);
#else
    return static_cast<std::size_t>(usage.ru_maxrss) * 1024u;
#endif
  }
#endif
  return 0;
}

std::string smd_cds_execution_record(const libsolvent::SmdCdsExecution& execution,
                                     std::size_t atoms) {
  if (execution.partition != libsolvent::SmdCdsPartition::UniformAtoms ||
      execution.rank_weight != 1.0)
    throw std::runtime_error("non-MPI performance example requires uniform SMD CDS ownership");
  if (execution.recorded) {
    const auto& space = execution.execution_space;
    if (space.empty() || space == "not-recorded" ||
        space.find_first_of(",;\r\n") != std::string::npos ||
        space.find('\0') != std::string::npos)
      throw std::runtime_error("invalid recorded SMD CDS execution space");
    if (execution.host_thread_capacity == 0 || execution.owner_begin > atoms ||
        execution.owner_count > atoms-execution.owner_begin)
      throw std::runtime_error("invalid SMD CDS host capacity or ownership range");
    if (!std::isfinite(execution.estimated_work) ||
        !std::isfinite(execution.minimum_job_estimated_work) ||
        !std::isfinite(execution.maximum_job_estimated_work))
      throw std::runtime_error("SMD CDS work estimates must be finite");
    if (execution.owner_jobs > std::min(execution.host_thread_capacity,
                                        execution.owner_count))
      throw std::runtime_error("SMD CDS owner jobs exceed capacity or owner count");
    if (execution.owner_count == 0) {
      if (execution.owner_jobs != 0 || execution.estimated_work != 0.0 ||
          execution.minimum_job_estimated_work != 0.0 ||
          execution.maximum_job_estimated_work != 0.0)
        throw std::runtime_error("empty SMD CDS ownership must have zero jobs and work");
    } else if (execution.owner_jobs == 0 || execution.estimated_work <= 0.0 ||
               execution.minimum_job_estimated_work <= 0.0 ||
               execution.maximum_job_estimated_work < execution.minimum_job_estimated_work) {
      throw std::runtime_error("nonempty SMD CDS ownership requires positive jobs and work");
    }
  }
  std::ostringstream output;
  output.exceptions(std::ios::badbit | std::ios::failbit);
  output << std::boolalpha
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << ", smd-cds-execution-recorded=" << execution.recorded
         << ", smd-cds-execution-space="
         << (execution.recorded ? execution.execution_space : "not-recorded")
         << ", smd-cds-execution-scope="
         << (execution.recorded ? "base-geometry-last-repeat" : "not-recorded")
         << ", smd-cds-execution-partition-mode="
         << libsolvent::examples::smd_cds_partition_name(execution.partition)
         << ", smd-cds-execution-rank-weight=" << execution.rank_weight;
  if (execution.recorded) {
    output << ", smd-cds-execution-host-thread-capacity=" << execution.host_thread_capacity
           << ", smd-cds-execution-owner-begin=" << execution.owner_begin
           << ", smd-cds-execution-owner-count=" << execution.owner_count
           << ", smd-cds-execution-owner-jobs=" << execution.owner_jobs
           << ", smd-cds-execution-estimated-work=" << execution.estimated_work
           << ", smd-cds-execution-minimum-job-estimated-work=" << execution.minimum_job_estimated_work
           << ", smd-cds-execution-maximum-job-estimated-work=" << execution.maximum_job_estimated_work;
  }
  output << ", smd-cds-execution-work-estimate-kind=geometry-scheduling-proxy"
         << ", smd-cds-execution-work-estimate-measured=false"
         << ", smd-cds-execution-host-threads-busy-proven=false";
  return output.str();
}
}

int main(int argc, char** argv) {
  using namespace libsolvent;
  std::size_t surface_points = 64;
  std::size_t repeats = 3;
  std::size_t warmup = 1, molecules = 1;
  bool calibrate_cds = false, cds_calibration_controls = false;
  SmdCdsCalibrationOptions cds_calibration_options;
  bool swig = false;
  ContinuumSolver continuum_solver = ContinuumSolver::MatrixFree;
  bool solver_selected = false;
  ContinuumIterationOptions continuum_iteration;
  bool serial = false;
  bool deterministic = false;
  bool reaction_potential = false;
  ModelKind model = ModelKind::IEFPCM;
  SmdRadiiMode smd_radii_mode = SmdRadiiMode::Intrinsic;
  std::string model_name = "IEFPCM";
  DerivativeLevel derivatives = DerivativeLevel::Energy;
  std::string derivative_name = "energy";
  int device_id = -1;
  int threads = -1;
  ParallelOptions parallel;
  try {
    for (int index = 1; index < argc; ++index) {
      const std::string option(argv[index]);
      if (option == "--surface" && index + 1 < argc) {
        surface_points = parse_unsigned_count(argv[++index]);
      } else if (option == "--swig") {
        swig = true;
      } else if (option == "--molecules" && index + 1 < argc) {
        molecules = parse_unsigned_count(argv[++index]);
      } else if (option == "--warmup" && index + 1 < argc) {
        warmup = parse_unsigned_count(argv[++index]);
      } else if (option == "--repeats" && index + 1 < argc) {
        repeats = parse_unsigned_count(argv[++index]);
      } else if (option == "--calibrate-cds") {
        calibrate_cds = true;
      } else if (option == "--cds-calibration-owners" && index + 1 < argc) {
        cds_calibration_options.sample_owners = parse_unsigned_count(argv[++index]);
        cds_calibration_controls = true;
      } else if (option == "--cds-calibration-warmup" && index + 1 < argc) {
        cds_calibration_options.warmup = parse_unsigned_count(argv[++index]);
        cds_calibration_controls = true;
      } else if (option == "--cds-calibration-repeats" && index + 1 < argc) {
        cds_calibration_options.repeats = parse_unsigned_count(argv[++index]);
        cds_calibration_controls = true;
      } else if (option == "--cds-calibration-min-seconds" && index + 1 < argc) {
        cds_calibration_options.minimum_seconds = parse_finite_double(argv[++index]);
        cds_calibration_controls = true;
      } else if (option == "--cds-calibration-max-iterations" && index + 1 < argc) {
        cds_calibration_options.max_iterations_per_sample = parse_unsigned_count(argv[++index]);
        cds_calibration_controls = true;
      } else if (option == "--dense" || option == "--matrix-free" ||
                 option == "--surface-charge") {
        const auto selected = option == "--dense" ? ContinuumSolver::DenseCollocation
                              : option == "--matrix-free" ? ContinuumSolver::MatrixFree
                              : ContinuumSolver::SurfaceChargeApproximation;
        if (solver_selected && selected != continuum_solver) {
          std::cerr << "--dense, --matrix-free and --surface-charge are mutually exclusive\n";
          return 2;
        }
        continuum_solver = selected;
        solver_selected = true;
      } else if (option == "--restart" && index + 1 < argc) {
        continuum_iteration.restart = parse_unsigned_count(argv[++index]);
      } else if (option == "--continuum-iterations" && index + 1 < argc) {
        continuum_iteration.max_iterations = parse_unsigned_count(argv[++index]);
      } else if (option == "--continuum-tolerance" && index + 1 < argc) {
        continuum_iteration.relative_tolerance = parse_finite_double(argv[++index]);
      } else if (option == "--reaction-potential") {
        reaction_potential = true;
      } else if (option == "--gradient") {
        derivatives = DerivativeLevel::Gradient; derivative_name = "gradient";
      } else if (option == "--hessian") {
        derivatives = DerivativeLevel::Hessian; derivative_name = "hessian";
      } else if (option == "--model" && index + 1 < argc) {
        const std::string value(argv[++index]);
        if (value == "iefpcm") { model = ModelKind::IEFPCM; model_name = "IEFPCM"; }
        else if (value == "cosmo") { model = ModelKind::COSMO; model_name = "COSMO"; }
        else if (value == "smd") { model = ModelKind::SMD; model_name = "SMD"; }
        else { std::cerr << "--model must be iefpcm, cosmo, or smd\n"; return 2; }
      } else if (option == "--smd-radii" && index + 1 < argc) {
        const std::string value(argv[++index]);
        if (value == "intrinsic") smd_radii_mode = SmdRadiiMode::Intrinsic;
        else if (value == "provided") smd_radii_mode = SmdRadiiMode::AtomProvided;
        else { std::cerr << "--smd-radii must be intrinsic or provided\n"; return 2; }
      } else if (option == "--serial") {
        serial = true;
      } else if (option == "--deterministic") {
        deterministic = true;
      } else if (option == "--device" && index + 1 < argc) {
        device_id = parse_integer(argv[++index]);
      } else if (option == "--threads" && index + 1 < argc) {
        threads = parse_integer(argv[++index]);
      } else if (option == "--accelerator" && index + 1 < argc) {
        parallel.accelerator = accelerator_from_string(argv[++index]);
      } else {
        std::cerr << "usage: " << argv[0]
                  << " [--surface N] [--repeats N] [--dense|--matrix-free|--surface-charge] [--serial]"
                  << " [--restart N] [--continuum-iterations N] [--continuum-tolerance T]"
                  << " [--model iefpcm|cosmo|smd] [--swig] [--molecules N] [--warmup N]"
                  << " [--smd-radii intrinsic|provided]"
                  << " [--calibrate-cds] [--cds-calibration-owners N]"
                  << " [--cds-calibration-warmup N] [--cds-calibration-repeats N]"
                  << " [--cds-calibration-min-seconds S] [--cds-calibration-max-iterations N]"
                  << " [--gradient|--hessian] [--reaction-potential]"
                  << " [--device N] [--threads N]"
                  << " [--accelerator auto|cpu|cuda|hip|sycl]\n";
        return 2;
      }
    }
  } catch (const std::exception& error) {
    std::cerr << "invalid command line: " << error.what() << '\n';
    return 2;
  }

  const bool dense = continuum_solver == ContinuumSolver::DenseCollocation;
  const bool matrix_free = continuum_solver == ContinuumSolver::MatrixFree;
  if (repeats == 0) { std::cerr << "--repeats must be positive\n"; return 2; }
  if (cds_calibration_controls && !calibrate_cds) {
    std::cerr << "--cds-calibration-* controls require --calibrate-cds\n";
    return 2;
  }
  if (calibrate_cds && model != ModelKind::SMD) {
    std::cerr << "--calibrate-cds requires --model smd\n";
    return 2;
  }
  if (calibrate_cds && (cds_calibration_options.sample_owners == 0 ||
      cds_calibration_options.repeats == 0 ||
      cds_calibration_options.max_iterations_per_sample == 0 ||
      !std::isfinite(cds_calibration_options.minimum_seconds) ||
      cds_calibration_options.minimum_seconds <= 0.0)) {
    std::cerr << "CDS calibration owners, repeats, max iterations and minimum seconds must be positive\n";
    return 2;
  }

  if (serial) parallel.backend = ParallelBackend::Serial;
  parallel.deterministic = deterministic;
  parallel.device_id = device_id;
  parallel.threads_per_rank = threads;
  initialize_parallel(parallel);
  const auto capabilities = parallel_capabilities();
  Molecule water = examples::water_cluster(molecules);
  SolvationRequest request{std::move(water), solvent_parameters("water"), model,
                           derivatives, std::max<std::size_t>(surface_points, 4)};
  request.continuum_solver = continuum_solver;
  request.continuum_cavity = swig ? ContinuumCavity::SWIG : ContinuumCavity::HardSphere;
  request.continuum_iteration = continuum_iteration;
  request.smd_radii_mode = smd_radii_mode;
  request.parallel = parallel;
  request.parallel.deterministic = deterministic;
  request.parallel.smd_cds_partition = SmdCdsPartition::UniformAtoms;
  request.parallel.smd_cds_rank_weight = 1.0;
  if (reaction_potential)
    for (const auto& atom : request.molecule.atoms) request.reaction_potential_points.push_back(atom.position);

  std::string cds_calibration_record = ", smd-cds-calibration-enabled=false";
  if (calibrate_cds) {
    try {
      const auto calibration = calibrate_smd_cds_capacity(request, cds_calibration_options);
      cds_calibration_record = examples::smd_cds_calibration_record(calibration,
                                                                  cds_calibration_options);
    } catch (const std::exception& error) {
      std::cerr << "SMD CDS capacity calibration failed: " << error.what() << '\n';
      finalize_parallel();
      return 2;
    }
  }

  const std::size_t count = repeats;
  SolvationResult result;
  for (std::size_t repeat = 0; repeat < warmup; ++repeat) result = solve(request);
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t repeat = 0; repeat < count; ++repeat) result = solve(request);
  const auto stop = std::chrono::steady_clock::now();
  const double seconds = std::chrono::duration<double>(stop - start).count();
  std::string smd_cds_execution;
  try {
    smd_cds_execution = smd_cds_execution_record(result.smd_cds_execution,
                                               request.molecule.atoms.size());
  } catch (const std::exception& error) {
    std::cerr << "SMD CDS execution diagnostics failed: " << error.what() << '\n';
    finalize_parallel();
    return 2;
  }
  std::size_t surface_count = 0, zero_exposure = 0;
  if (swig) {
    const auto surface = swig_cavity_surface(request);
    surface_count = surface.points.size();
    for (const auto& point : surface.points) zero_exposure += point.exposure == 0.0;
  } else surface_count = density_cavity_surface(request).size();
  std::size_t estimated_bytes = surface_count *
      ((swig ? sizeof(SwigSurfacePoint) : sizeof(SurfacePoint)) + sizeof(double));
  // HardSphere counts original host operators; SWIG also counts retained LU
  // factors. Device copies and transient derivative vectors remain excluded.
  if (dense) estimated_bytes += (swig ? 2u : 1u) * (model == ModelKind::COSMO ? 1u : 2u) *
                               surface_count * surface_count * sizeof(double);
  if (matrix_free) {
    const std::size_t restart = std::min({request.continuum_iteration.restart,
                                        request.continuum_iteration.max_iterations, surface_count});
    // Krylov basis (execution space or host) and small host Hessenberg workspace; geometry/device
    // copies and all transient operator/derivative vectors are excluded.
    estimated_bytes += ((restart + 1) * surface_count + (restart + 1) * restart +
                         5 * restart + 1) * sizeof(double);
  }
  double maximum_gradient_norm = 0.0;
  for (const auto& value : result.gradient)
    maximum_gradient_norm = std::max(maximum_gradient_norm, norm(value));
  std::cout << std::setprecision(12)
            << "backend=" << (deterministic ? "deterministic-reference"
                                             : (serial ? "serial" : (kokkos_runtime_initialized() ? "kokkos" : "cpu")))
            << ", deterministic=" << std::boolalpha << deterministic
            << ", solver=" << (matrix_free ? "matrix-free" : dense ? "dense-collocation" : "surface-charge")
            << ", model=" << model_name
            << ", cavity=" << (swig ? "swig" : "hard-sphere")
            << ", molecules=" << molecules << ", atoms=" << request.molecule.atoms.size()
            << ", smd-radii=" << (model != ModelKind::SMD ? "n/a" :
                smd_radii_mode == SmdRadiiMode::Intrinsic ? "intrinsic" : "provided")
            << ", derivatives=" << derivative_name
            << ", execution-space=" << (use_kokkos(request.parallel) ? capabilities.execution_space : "Serial")
            << ", host-execution-space=" << capabilities.host_execution_space
            << ", memory-space=" << (use_kokkos(request.parallel) ? capabilities.memory_space : "HostSpace")
            << ", host-thread-count=" << capabilities.host_thread_count
            << ", visible-devices=" << capabilities.device_count
            << ", device-id=" << capabilities.device_id
            << ", krylov-location=" << (matrix_free && use_kokkos(request.parallel) ? "execution-space" : "host")
            << ", surface-points-per-atom=" << (swig ? request.swig.lebedev_points : request.surface_points_per_atom)
            << ", fixed-surface-points=" << surface_count
            << ", zero-exposure-points=" << zero_exposure
            << ", exposed-surface-points=" << surface_count-zero_exposure
            << ", electrostatics-location=" << (use_kokkos(request.parallel) ?
                dense ? "mixed-reference" : "execution-space" : "host")
            << ", gradient-contraction-location=" << (derivatives == DerivativeLevel::Energy ? "not-requested" :
                use_kokkos(request.parallel) ? "execution-space" : "host")
            << ", cds-location=" << (model == ModelKind::SMD ? "host" : "not-used")
            << ", smd-cds-rank-weight-policy=uniform"
            << smd_cds_execution
            << cds_calibration_record
            << ", warmup-solves=" << warmup
            << ", repeats=" << count
            << ", energy=" << result.energy
            << ", max-gradient-norm=" << maximum_gradient_norm
            << ", hessian-elements=" << result.hessian.size()
            << ", iterations=" << result.iterations
            << ", residual=" << result.residual
            << ", converged=" << result.converged
            << ", gmres-restart=" << request.continuum_iteration.restart
            << ", estimated-working-set-bytes=" << estimated_bytes
            << ", peak-rss-bytes=" << peak_rss_bytes()
            << ", seconds=" << seconds
            << ", solves-per-second=" << (seconds > 0.0 ? count / seconds : 0.0)
            << '\n';
  if (!result.reaction_potential.empty()) {
    std::cout << "reaction-potential-eV-per-e=";
    for (double value : result.reaction_potential) std::cout << value << ' ';
    std::cout << '\n';
  }
  finalize_parallel();
}
