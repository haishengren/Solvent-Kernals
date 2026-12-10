#include "libsolvent/libsolvent.hpp"
#include "mpi_example_runtime.hpp"
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

const char *long_range_path_name(libsolvent::RismLongRangePath path) {
  switch (path) {
  case libsolvent::RismLongRangePath::Disabled:
    return "disabled";
  case libsolvent::RismLongRangePath::ReciprocalFFT:
    return "reciprocal-fft";
  case libsolvent::RismLongRangePath::RealSpaceAsymptotic:
    return "real-space-asymptotic";
  }
  return "unknown";
}

// LJ/charge probe for exercising an external bulk response. The illustrative
// probe parameters do not represent a calibrated molecular force field.
int main(int argc, char **argv) {
  using namespace libsolvent;
  SolvationRequest request;
  request.model = ModelKind::RISM3D;
  request.rism_equation = RismEquation::OrnsteinZernike;
  request.rism_mixing = 0.1;
  request.max_iterations = 2000;
  Atom probe{6, 0.0, 1.7, {0.0, 0.0, 0.0}, 3.4, 0.01};
  std::string path;
  std::string bulk_response_path;
  bool mpi = false;
  bool local_response = false;
  std::string seed_name = "independent";
  bool reaction_potential = false;
  bool auto_grid = false, explicit_center = false;
  double padding = 0.0;
  double inverse_debye_override = -1.0;
  int rank = 0;
  int world = 1;
  bool runtime = false;
  bool phase_plan = false, describe_only = false, staged = false,
       staged_step = false;
  std::size_t repeats = 1, warmup = 0;
  try {
    bool backend_selected = false;
    auto select_backend = [&](ParallelBackend backend) {
      if (backend_selected && request.parallel.backend != backend)
        throw std::invalid_argument(
            "choose one of --serial, --kokkos and --mpi");
      request.parallel.backend = backend;
      backend_selected = true;
    };
    auto unsigned_value = [](const std::string &value) {
      std::size_t result = 0;
      const auto [end, error] =
          std::from_chars(value.data(), value.data() + value.size(), result);
      if (error != std::errc{} || end != value.data() + value.size())
        throw std::invalid_argument("expected a non-negative integer: " +
                                    value);
      return result;
    };
    auto real_value = [](const std::string &value) {
      std::size_t consumed = 0;
      const double result = std::stod(value, &consumed);
      if (consumed != value.size() || !std::isfinite(result))
        throw std::invalid_argument("expected a finite number: " + value);
      return result;
    };
    auto integer_value = [](const std::string &value) {
      int result = 0;
      const auto [end, error] =
          std::from_chars(value.data(), value.data() + value.size(), result);
      if (error != std::errc{} || end != value.data() + value.size())
        throw std::invalid_argument("expected an integer: " + value);
      return result;
    };
    for (int arg = 1; arg < argc; ++arg) {
      const std::string option = argv[arg];
      auto value = [&]() -> std::string {
        if (++arg >= argc)
          throw std::invalid_argument("missing value for " + option);
        return argv[arg];
      };
      if (option == "--help") {
        std::cout
            << "Usage: libsolvent_rism_oz_demo --xvv FILE "
               "[--serial|--kokkos|--mpi]\n"
            << "  --bulk-response FILE [--local-response]  use a real-space OZ response\n"
            << "  --grid N --spacing ANGSTROM --mix FRACTION --iterations N "
               "--tolerance VALUE\n"
            << "  --grid-center X Y Z --probe-position X Y Z "
               "--auto-grid-padding ANGSTROM\n"
            << "  --sigma ANGSTROM --epsilon EV --charge E --hnc --gradient --hessian "
               "--reaction-potential\n"
            << "  --hessian-seed independent|copy-direct|reflect-direct|closure-transport|projected-closure\n"
            << "  --long-range disabled|neutral|ionic --smearing ANGSTROM\n"
            << "  --inverse-debye VALUE  override XVV kappa (A^-1) for ionic tests\n"
            << "  --diis --diis-history N --diis-warmup N "
               "--diis-regularization VALUE\n"
            << "  --diis-coefficient-limit VALUE --diis-restart-factor VALUE\n"
            << "  --xvv-k0  apply Amber XVV BACKGROUND_CORRECTION/DELHV0\n"
            << "  --threads N --device N --accelerator auto|cpu|cuda|hip|sycl\n"
            << "  --host-staged|--device-direct --repeats N --warmup N\n"
            << "  --phase-plan  print the backend-neutral OZ phase graph\n"
            << "  --describe-only  parse XVV and print metadata without solving\n"
            << "  --staged  run owning OZ loop and reuse plans for repeats\n"
            << "  --staged-step  use checked public execute for every phase\n"
            << "Illustrative LJ/charge probe; energies in eV, derivatives in "
               "eV/Angstrom.\n";
        return 0;
      } else if (option == "--xvv")
        path = value();
      else if (option == "--bulk-response")
        bulk_response_path = value();
      else if (option == "--local-response")
        local_response = true;
      else if (option == "--serial")
        select_backend(ParallelBackend::Serial);
      else if (option == "--kokkos")
        select_backend(ParallelBackend::Kokkos);
      else if (option == "--mpi") {
        select_backend(ParallelBackend::MPI);
        mpi = true;
      } else if (option == "--grid")
        request.grid_points = unsigned_value(value());
      else if (option == "--spacing")
        request.grid_spacing = real_value(value());
      else if (option == "--grid-center") {
        request.rism_grid_center = {real_value(value()), real_value(value()),
                                    real_value(value())};
        explicit_center = true;
      } else if (option == "--probe-position")
        probe.position = {real_value(value()), real_value(value()),
                          real_value(value())};
      else if (option == "--auto-grid-padding") {
        padding = real_value(value());
        auto_grid = true;
      } else if (option == "--mix")
        request.rism_mixing = real_value(value());
      else if (option == "--diis")
        request.rism_iteration.acceleration = RismAcceleration::DIIS;
      else if (option == "--hessian-seed") {
        seed_name = value();
        if (seed_name == "independent") request.rism_iteration.hessian_seed = RismHessianSeed::Independent;
        else if (seed_name == "copy-direct") request.rism_iteration.hessian_seed = RismHessianSeed::CopyDirect;
        else if (seed_name == "reflect-direct") request.rism_iteration.hessian_seed = RismHessianSeed::ReflectDirect;
        else if (seed_name == "closure-transport") request.rism_iteration.hessian_seed = RismHessianSeed::ClosureTransport;
        else if (seed_name == "projected-closure") request.rism_iteration.hessian_seed = RismHessianSeed::ProjectedClosure;
        else throw std::invalid_argument("unknown OZ Hessian seed");
      }
      else if (option == "--diis-history")
        request.rism_iteration.history = unsigned_value(value());
      else if (option == "--diis-warmup")
        request.rism_iteration.warmup = unsigned_value(value());
      else if (option == "--diis-regularization")
        request.rism_iteration.regularization = real_value(value());
      else if (option == "--diis-coefficient-limit")
        request.rism_iteration.coefficient_limit = real_value(value());
      else if (option == "--diis-restart-factor")
        request.rism_iteration.restart_factor = real_value(value());
      else if (option == "--xvv-k0")
        request.rism_apply_xvv_k0_correction = true;
      else if (option == "--iterations")
        request.max_iterations = unsigned_value(value());
      else if (option == "--tolerance")
        request.convergence_threshold = real_value(value());
      else if (option == "--sigma")
        probe.rism_lj_sigma = real_value(value());
      else if (option == "--epsilon")
        probe.rism_lj_epsilon = real_value(value());
      else if (option == "--charge")
        probe.charge = real_value(value());
      else if (option == "--smearing")
        request.rism_charge_smearing = real_value(value());
      else if (option == "--inverse-debye")
        inverse_debye_override = real_value(value());
      else if (option == "--long-range") {
        const auto treatment = value();
        if (treatment == "disabled") request.rism_long_range_treatment = RismLongRangeTreatment::Disabled;
        else if (treatment == "neutral") request.rism_long_range_treatment = RismLongRangeTreatment::NeutralSolvent;
        else if (treatment == "ionic") request.rism_long_range_treatment = RismLongRangeTreatment::IonicSolvent;
        else throw std::invalid_argument("--long-range must be disabled, neutral or ionic");
      }
      else if (option == "--reaction-potential")
        reaction_potential = true;
      else if (option == "--staged")
        staged = true;
      else if (option == "--staged-step")
        staged = staged_step = true;
      else if (option == "--phase-plan")
        phase_plan = true;
      else if (option == "--describe-only")
        describe_only = true;
      else if (option == "--hnc")
        request.rism_closure = RismClosure::HNC;
      else if (option == "--gradient")
        request.derivatives = DerivativeLevel::Gradient;
      else if (option == "--hessian")
        request.derivatives = DerivativeLevel::Hessian;
      else if (option == "--threads")
        request.parallel.threads_per_rank = integer_value(value());
      else if (option == "--accelerator")
        request.parallel.accelerator = accelerator_from_string(value());
      else if (option == "--device")
        request.parallel.device_id = integer_value(value());
      else if (option == "--repeats")
        repeats = unsigned_value(value());
      else if (option == "--warmup")
        warmup = unsigned_value(value());
      else if (option == "--host-staged")
        request.parallel.halo_transport = HaloTransport::HostStaged;
      else if (option == "--device-direct")
        request.parallel.halo_transport = HaloTransport::DeviceDirect;
      else
        throw std::invalid_argument("unknown option: " + option);
    }
    if (auto_grid && explicit_center)
      throw std::invalid_argument(
          "choose --grid-center or --auto-grid-padding");
    if (path.empty())
      throw std::invalid_argument("--xvv FILE is required");
    if (repeats == 0)
      throw std::invalid_argument("--repeats must be positive");
    if (mpi && request.parallel.backend != ParallelBackend::MPI)
      throw std::invalid_argument(
          "--mpi cannot be combined with --serial or --kokkos");
#ifdef LIBSOLVENT_HAS_MPI
    if (mpi) {
      if (!libsolvent::examples::initialize_mpi_example(&argc, &argv)) return 2;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      MPI_Comm_size(MPI_COMM_WORLD, &world);
    }
#else
    if (mpi)
      throw std::invalid_argument("this build does not support MPI");
#endif
    request.parallel.rank = rank;
    request.parallel.world_size = world;
    const auto start = std::chrono::steady_clock::now();
    initialize_parallel(request.parallel);
    runtime = true;
    const auto bulk = mpi ? load_amber_xvv_mpi(path) : load_amber_xvv(path);
    apply_amber_xvv(request.solvent, bulk);
    if (inverse_debye_override >= 0.0)
      request.solvent.rism_inverse_debye_length = inverse_debye_override;
    request.molecule.atoms = {probe};
    if (reaction_potential)
      request.reaction_potential_points = {probe.position};
    const auto domain =
        auto_grid
            ? (mpi ? configure_rism_grid_mpi(request, padding,
                                             request.grid_points)
                   : configure_rism_grid(request, padding, request.grid_points))
            : rism_grid_domain(request);
    if (local_response && !mpi)
      throw std::invalid_argument(
          "--local-response requires the --mpi backend");
    if (local_response && bulk_response_path.empty())
      throw std::invalid_argument(
          "--local-response requires --bulk-response FILE");
    if (!bulk_response_path.empty()) {
      request.solvent.rism_radial_susceptibility = {};
      if (local_response) {
        auto local = load_rism_bulk_susceptibility_mpi(
            bulk_response_path, request.solvent.rism_sites.size(),
            request.grid_points);
        apply_rism_bulk_susceptibility_local(request.solvent, std::move(local));
      } else {
        request.solvent.rism_bulk_susceptibility =
            load_rism_bulk_susceptibility(
                bulk_response_path, request.solvent.rism_sites.size(),
                request.grid_points);
      }
    }
    if (phase_plan && rank == 0) {
      const auto plan = describe_rism_phase_graph(request);
      std::cout << "phase-graph="
                << (plan.frequency_domain ? "frequency" : "reference")
                << ", distributed=" << std::boolalpha << plan.distributed
                << ", global-cells=" << plan.global_cells
                << ", local-cells=" << plan.local_cells
                << ", estimated-peak-retained-bytes="
                << plan.estimated_peak_retained_bytes << '\n';
      for (std::size_t index = 0; index < plan.nodes.size(); ++index) {
        const auto &node = plan.nodes[index];
        std::cout << "phase " << index << " " << node.name << " deps=";
        for (const auto dependency : node.dependencies)
          std::cout << dependency << ',';
        std::cout << " work=" << node.parallel_work_items
                  << " retained-bytes=" << node.retained_bytes
                  << " device=" << node.device_resident << '\n';
      }
    }
    if (describe_only) {
      if (rank == 0)
        std::cout << std::setprecision(12)
                  << "xvv-description=sites=" << bulk.sites.size()
                  << ", radial-samples=" << bulk.susceptibility.sample_count
                  << ", temperature-K=" << bulk.temperature
                  << ", dielectric=" << bulk.dielectric
                  << ", compressibility-A3=" << bulk.compressibility
                  << ", charge-smearing-A=" << bulk.charge_smearing
                  << ", kappa-A-1=" << bulk.inverse_debye_length
                  << ", reciprocity-max-absolute-error-A-3="
                  << bulk.reciprocity_max_absolute_error
                  << ", reciprocity-max-relative-correction="
                  << bulk.reciprocity_max_relative_correction << '\n';
      finalize_parallel();
      runtime = false;
#ifdef LIBSOLVENT_HAS_MPI
      if (mpi)
        MPI_Finalize();
#endif
      return 0;
    }
    // One-shot includes fresh workspace setup in every solve. Staged reports
    // constructor setup separately, then retains plans across warmup/repeats.
    const auto setup_start = std::chrono::steady_clock::now();
    std::unique_ptr<RismOzStageProgram> program;
    if (staged)
      program = std::make_unique<RismOzStageProgram>(request);
    const double setup_seconds = staged ? std::chrono::duration<double>(
        std::chrono::steady_clock::now() - setup_start).count() : 0.0;
    std::size_t staged_executions = 0;
    auto staged_run = [&]() -> const SolvationResult & {
      if (program->status().next_stage == RismOzStage::Complete)
        program->restart();
      if (staged_step) {
        while (program->status().next_stage != RismOzStage::Complete) {
          program->execute(program->status().next_stage);
          ++staged_executions;
        }
        return program->result();
      }
      const auto &cached = program->run();
      // Successful loops have Potential, R Response/Closure pairs, R-1
      // Mixing stages and Finalize, including an optional final unmixed probe.
      staged_executions += 1 + 3 * program->status().response_applications;
      return cached;
    };
    for (std::size_t repeat = 0; repeat < warmup; ++repeat)
      if (staged) (void)staged_run(); else (void)solve(request);
    staged_executions = 0;
#ifdef LIBSOLVENT_HAS_MPI
    if (mpi)
      MPI_Barrier(MPI_COMM_WORLD);
#endif
    const auto solve_start = std::chrono::steady_clock::now();
    SolvationResult result;
    double iteration_sum = 0.0;
    for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
      if (staged)
        iteration_sum += static_cast<double>(staged_run().iterations);
      else {
        result = solve(request);
        iteration_sum += static_cast<double>(result.iterations);
      }
    }
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - solve_start).count();
    // Borrowed staged results are copied once, outside repeat timing.
    if (staged) result = program->result();
    double wall_seconds = seconds, setup_wall_seconds = setup_seconds;
    const auto capabilities = parallel_capabilities();
    const int placement[] = {capabilities.device_count, capabilities.device_id,
                              capabilities.mpi_local_rank,
                              capabilities.host_thread_count};
    int placement_min[4], placement_max[4];
    for (int item = 0; item < 4; ++item)
      placement_min[item] = placement_max[item] = placement[item];
#ifdef LIBSOLVENT_HAS_MPI
    if (mpi) {
      MPI_Allreduce(&setup_seconds, &setup_wall_seconds, 1, MPI_DOUBLE, MPI_MAX,
                    MPI_COMM_WORLD);
      MPI_Allreduce(&seconds, &wall_seconds, 1, MPI_DOUBLE, MPI_MAX,
                    MPI_COMM_WORLD);
      MPI_Allreduce(placement, placement_min, 4, MPI_INT, MPI_MIN,
                    MPI_COMM_WORLD);
      MPI_Allreduce(placement, placement_max, 4, MPI_INT, MPI_MAX,
                    MPI_COMM_WORLD);
    }
#endif
    if (rank == 0) {
      std::cout
          << std::setprecision(12) << "backend="
          << (mpi ? "mpi" : (use_kokkos(request.parallel) ? "kokkos" : "serial"))
          << ", equation=OZ, closure="
          << (request.rism_closure == RismClosure::KH ? "KH" : "HNC")
          << ", sites=" << bulk.sites.size()
          << ", radial-samples=" << bulk.susceptibility.sample_count
          << ", xvv-reciprocity-max-absolute-error-A-3="
          << bulk.reciprocity_max_absolute_error
          << ", xvv-reciprocity-max-relative-correction="
          << bulk.reciprocity_max_relative_correction
          << ", real-space-response=" << !bulk_response_path.empty()
          << ", response-local=" << local_response
          << ", grid-points=" << domain.points
          << ", grid-spacing-A=" << domain.spacing
          << ", grid-center-A=" << domain.center.x << ':' << domain.center.y
          << ':' << domain.center.z << ", grid-first-A=" << domain.first_point.x
          << ':' << domain.first_point.y << ':' << domain.first_point.z
          << ", grid-last-A=" << domain.last_point.x << ':'
          << domain.last_point.y << ':' << domain.last_point.z
          << ", auto-grid=" << std::boolalpha << auto_grid
          << ", grid-padding-A=" << padding
          << ", temperature-K=" << bulk.temperature
          << ", probe-charge-e=" << probe.charge
          << ", execution=" << capabilities.execution_space
          << ", execution-space="
          << (use_kokkos(request.parallel) ? capabilities.execution_space
                                           : "Serial")
          << ", memory-space="
          << (use_kokkos(request.parallel) ? capabilities.memory_space : "HostSpace")
          << ", host-thread-count=" << capabilities.host_thread_count
          << ", visible-devices=" << capabilities.device_count
          << ", device-id=" << capabilities.device_id
          << ", mpi-world-size=" << world
          << ", MPI local rank=" << capabilities.mpi_local_rank
          << ", placement-visible-devices-min=" << placement_min[0]
          << ", placement-visible-devices-max=" << placement_max[0]
          << ", placement-device-id-min=" << placement_min[1]
          << ", placement-device-id-max=" << placement_max[1]
          << ", placement-local-rank-min=" << placement_min[2]
          << ", placement-local-rank-max=" << placement_max[2]
          << ", placement-host-threads-min=" << placement_min[3]
          << ", placement-host-threads-max=" << placement_max[3]
          << ", halo-transport="
          << (mpi && world > 1
                  ? (use_device_direct_mpi(request.parallel) ? "DeviceDirect"
                                                            : "HostStaged")
                  : "none")
          << ", physics-execution="
          << (use_kokkos(request.parallel) ? capabilities.execution_space
                                           : "Serial")
          << ", response-spectrum-local-bytes="
          << result.rism_response_spectrum_bytes
          << ", long-range-path="
          << long_range_path_name(result.rism_long_range_path)
          << ", xvv-k0=" << request.rism_apply_xvv_k0_correction
          << ", energy-eV=" << result.energy
          << ", iterations=" << result.iterations
          << ", converged=" << std::boolalpha << result.converged
          << ", tolerance=" << request.convergence_threshold
          << ", iteration-sum=" << iteration_sum

          << ", residual=" << result.residual << ", acceleration="
          << (request.rism_iteration.acceleration == RismAcceleration::DIIS
                  ? "diis"
                  : "linear")
          << ", diis-history="
          << (request.rism_iteration.acceleration == RismAcceleration::DIIS
                  ? request.rism_iteration.history
                  : 0)
          << ", diis-warmup=" << request.rism_iteration.warmup
          << ", diis-regularization=" << request.rism_iteration.regularization
          << ", diis-coefficient-limit="
          << request.rism_iteration.coefficient_limit
          << ", diis-restart-factor=" << request.rism_iteration.restart_factor
          << ", acceleration-steps=" << result.rism_acceleration_steps
          << ", history-restarts=" << result.rism_history_restarts
          << ", hessian-seed=" << seed_name
          << ", plus-iterations=" << result.rism_hessian_plus_iterations
          << ", minus-iterations=" << result.rism_hessian_minus_iterations
          << ", projected-starts=" << result.rism_hessian_projected_starts
          << ", max-displaced-residual=" << result.rism_hessian_max_residual
          << ", distributed=" << std::boolalpha << result.distributed
          << ", staged=" << staged << ", staged-step=" << staged_step
          << ", staged-setup-seconds=" << setup_wall_seconds
          << ", staged-executions=" << staged_executions
          << ", staged-response-applications="
          << (staged ? program->status().response_applications : 0)
          << ", repeats=" << repeats << ", warmup=" << warmup
          << ", seconds=" << seconds
          << ", wall-seconds=" << wall_seconds
          << ", solve-seconds-per-repeat=" << wall_seconds / repeats
          << ", site-cell-iterations="
          << static_cast<double>(domain.points) * domain.points * domain.points *
                 bulk.sites.size() * iteration_sum
          << ", solves-per-second="
          << (wall_seconds > 0.0 ? repeats / wall_seconds : 0.0)
          << ", elapsed-seconds="
          << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           start)
                 .count()
          << '\n';
      if (!result.reaction_potential.empty())
        std::cout << "reaction-potential-eV-per-e="
                  << result.reaction_potential[0] << '\n';
      if (!result.gradient.empty())
        std::cout << "gradient-eV-per-A=" << result.gradient[0].x << ','
                  << result.gradient[0].y << ',' << result.gradient[0].z
                  << '\n';
      if (!result.hessian.empty()) {
        std::cout << "hessian-eV-per-A2=";
        for (double entry : result.hessian)
          std::cout << entry << ' ';
        std::cout << '\n';
      }
    }
    // The owning workspace contains Kokkos execution-space/FFT resources.
    // Release it while both runtimes are still active.
    program.reset();
    finalize_parallel();
    runtime = false;
#ifdef LIBSOLVENT_HAS_MPI
    if (mpi)
      MPI_Finalize();
#endif
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "OZ demo rank " << rank << ": " << error.what() << '\n';
#ifdef LIBSOLVENT_HAS_MPI
    if (mpi && mpi_runtime_initialized())
      MPI_Abort(MPI_COMM_WORLD, 2);
#endif
    if (runtime)
      finalize_parallel();
    return 2;
  }
}
