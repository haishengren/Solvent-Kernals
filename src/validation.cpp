#include "libsolvent/validation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libsolvent {
namespace {

void require_finite(double value, const char *name) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(std::string(name) + " must be finite");
  }
}

void require_nonnegative_finite(double value, const char *name) {
  require_finite(value, name);
  if (value < 0.0) {
    throw std::invalid_argument(std::string(name) + " must be non-negative");
  }
}

} // namespace

void validate_rism_grid_options(const SolvationRequest &request) {
  if (request.grid_points == 0)
    throw std::invalid_argument("RISM grid_points must be positive");
  require_finite(request.grid_spacing, "RISM grid spacing");
  if (request.grid_spacing <= 0.0)
    throw std::invalid_argument("RISM grid spacing must be positive");
  require_finite(request.rism_grid_center.x, "RISM grid center x");
  require_finite(request.rism_grid_center.y, "RISM grid center y");
  require_finite(request.rism_grid_center.z, "RISM grid center z");
  if (request.rism_equation != RismEquation::OrnsteinZernike &&
      (request.rism_grid_center.x != 0.0 || request.rism_grid_center.y != 0.0 ||
       request.rism_grid_center.z != 0.0))
    throw std::invalid_argument(
        "a shifted RISM grid requires the OrnsteinZernike equation");

  // The standard OZ kernels construct coordinates directly from the request
  // rather than going through configure_rism_grid().  Check the same endpoint
  // arithmetic here so a finite but extreme center cannot turn into an
  // infinite grid point inside a potential or force kernel.
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const double half_extent =
      0.5 * static_cast<double>(n - 1) * request.grid_spacing;
  const double cell_volume = std::pow(request.grid_spacing, 3);
  if (!std::isfinite(half_extent) || !std::isfinite(cell_volume) ||
      cell_volume <= 0.0)
    throw std::invalid_argument(
        "RISM grid extent or cell volume is not representable with the requested spacing");
  const auto representable = [&](double center, const char *axis) {
    const double first = center - half_extent;
    const double last = center + half_extent;
    if (!std::isfinite(first) || !std::isfinite(last) || first >= last ||
        request.grid_spacing < std::nextafter(first, last) - first ||
        request.grid_spacing < last - std::nextafter(last, first))
      throw std::invalid_argument(std::string("RISM grid ") + axis +
                                  " coordinates are not representable");
  };
  representable(request.rism_grid_center.x, "x");
  representable(request.rism_grid_center.y, "y");
  representable(request.rism_grid_center.z, "z");
}

void validate_rism_iteration_options(const SolvationRequest &request) {
  const auto &iteration = request.rism_iteration;
  switch (iteration.hessian_seed) {
  case RismHessianSeed::Independent: break;
  case RismHessianSeed::CopyDirect:
  case RismHessianSeed::ReflectDirect:
  case RismHessianSeed::ClosureTransport:
  case RismHessianSeed::ProjectedClosure:
    if (request.rism_equation != RismEquation::OrnsteinZernike)
      throw std::invalid_argument("correlation seeds require the OrnsteinZernike equation");
    break;
  default: throw std::invalid_argument("invalid OZ Hessian seed");
  }
  if (iteration.acceleration != RismAcceleration::LinearMixing &&
      iteration.acceleration != RismAcceleration::DIIS)
    throw std::invalid_argument("invalid RISM acceleration method");
  if (iteration.acceleration == RismAcceleration::DIIS) {
    if (request.rism_equation != RismEquation::OrnsteinZernike)
      throw std::invalid_argument(
          "RISM DIIS requires the OrnsteinZernike equation");
    if (iteration.history < 2 || iteration.history > 16)
      throw std::invalid_argument("RISM DIIS history must be in [2,16]");
    require_finite(request.rism_mixing, "rism_mixing");
    if (request.rism_mixing <= 0.0)
      throw std::invalid_argument("RISM DIIS requires positive rism_mixing");
    require_finite(iteration.regularization, "RISM DIIS regularization");
    if (iteration.regularization <= 0.0 || iteration.regularization > 1.0)
      throw std::invalid_argument("RISM DIIS regularization must be in (0,1]");
    require_finite(iteration.coefficient_limit, "RISM DIIS coefficient limit");
    if (iteration.coefficient_limit < 1.0)
      throw std::invalid_argument(
          "RISM DIIS coefficient limit must be at least 1");
    require_finite(iteration.restart_factor, "RISM DIIS restart factor");
    if (iteration.restart_factor <= 1.0)
      throw std::invalid_argument(
          "RISM DIIS restart factor must be greater than 1");
  }
}

void validate_request(const SolvationRequest &request) {
  if (request.parallel.smd_cds_partition == SmdCdsPartition::CapacityWeightedCost) {
    if (request.model != ModelKind::SMD || request.continuum_solver != ContinuumSolver::MatrixFree ||
        !request.solvent.smd_parameterized ||
        (!request.electron_density.empty() && (request.use_density_cavity || request.use_density_isosurface)))
      throw std::invalid_argument("CapacityWeightedCost requires MatrixFree parameterized density-independent SMD CDS");
    const bool collective = request.parallel.backend == ParallelBackend::MPI ||
        (request.parallel.backend == ParallelBackend::Auto && mpi_runtime_initialized());
    if (!collective || !mpi_runtime_initialized())
      throw std::invalid_argument("CapacityWeightedCost requires an active MPI SMD request");
  }
  require_nonnegative_finite(request.parallel.continuum_rank_weight,
                             "continuum_rank_weight");
  const bool distributed_rows = request.parallel.backend == ParallelBackend::MPI ||
      (request.parallel.backend == ParallelBackend::Auto && mpi_runtime_initialized());
  if (distributed_rows && request.parallel.continuum_rank_weight != 1.0 &&
      (request.model == ModelKind::RISM3D ||
       request.continuum_solver != ContinuumSolver::MatrixFree))
    throw std::invalid_argument(
        "continuum_rank_weight applies to MPI continuum MatrixFree requests");
  // Public enums are value types at the ABI boundary.  Reject values that did
  // not come from this build before dispatching to a switch or interpreting a
  // non-zero value as a valid derivative/closure mode.  Without this guard an
  // invalid `DerivativeLevel` silently selected the gradient path and an
  // invalid `RismClosure` silently selected KH, which made malformed driver
  // requests appear successful.
  switch (request.model) {
    case ModelKind::IEFPCM:
    case ModelKind::COSMO:
    case ModelKind::SMD:
    case ModelKind::RISM3D:
      break;
    default:
      throw std::invalid_argument("invalid implicit-solvation model kind");
  }
  switch (request.derivatives) {
    case DerivativeLevel::Energy:
    case DerivativeLevel::Gradient:
    case DerivativeLevel::Hessian:
      break;
    default:
      throw std::invalid_argument("invalid derivative level");
  }
  switch (request.rism_closure) {
    case RismClosure::KH:
    case RismClosure::HNC:
      break;
    default:
      throw std::invalid_argument("invalid RISM closure");
  }
  switch (request.continuum_solver) {
    case ContinuumSolver::SurfaceChargeApproximation:
    case ContinuumSolver::DenseCollocation:
    case ContinuumSolver::MatrixFree:
      break;
    default:
      throw std::invalid_argument("invalid continuum solver");
  }
  switch (request.continuum_cavity) {
    case ContinuumCavity::HardSphere:
    case ContinuumCavity::SWIG:
      break;
    default:
      throw std::invalid_argument("invalid continuum cavity discretization");
  }
  if (request.continuum_cavity == ContinuumCavity::SWIG) {
    if (request.model == ModelKind::RISM3D)
      throw std::invalid_argument("SWIG is only available for continuum models");
    if (request.continuum_solver != ContinuumSolver::DenseCollocation &&
        request.continuum_solver != ContinuumSolver::MatrixFree)
      throw std::invalid_argument(
          "SWIG requires DenseCollocation or MatrixFree");
    if (request.continuum_solver == ContinuumSolver::DenseCollocation &&
        (request.parallel.backend != ParallelBackend::Serial ||
         (request.parallel.accelerator != Accelerator::Auto &&
          request.parallel.accelerator != Accelerator::CPU)))
      throw std::invalid_argument("SWIG DenseCollocation requires Serial CPU");
    if (request.use_density_cavity || request.use_density_isosurface)
      throw std::invalid_argument(
          "SWIG currently requires a fixed density-independent atomic-sphere cavity");
    if (request.swig.lebedev_points != 302)
      throw std::invalid_argument(
          "SWIG currently supports only the calibrated 302-point Lebedev rule");
  }
  switch (request.rism_equation) {
    case RismEquation::ReferenceFunctional:
    case RismEquation::OrnsteinZernike:
      break;
    default:
      throw std::invalid_argument("invalid RISM equation");
  }
  switch (request.rism_long_range_treatment) {
    case RismLongRangeTreatment::Disabled:
    case RismLongRangeTreatment::NeutralSolvent:
    case RismLongRangeTreatment::IonicSolvent:
      break;
    default:
      throw std::invalid_argument("invalid RISM long-range treatment");
  }
  switch (request.rism_iteration.acceleration) {
    case RismAcceleration::LinearMixing:
    case RismAcceleration::DIIS:
      break;
    default:
      throw std::invalid_argument("invalid RISM acceleration method");
  }
  switch (request.smd_radii_mode) {
    case SmdRadiiMode::Intrinsic:
    case SmdRadiiMode::AtomProvided:
      break;
    default:
      throw std::invalid_argument("invalid SMD radii mode");
  }
  switch (request.parallel.backend) {
    case ParallelBackend::Auto:
    case ParallelBackend::Serial:
    case ParallelBackend::Kokkos:
    case ParallelBackend::MPI:
      break;
    default:
      throw std::invalid_argument("invalid parallel backend");
  }
  switch (request.parallel.accelerator) {
    case Accelerator::Auto:
    case Accelerator::CPU:
    case Accelerator::CUDA:
    case Accelerator::HIP:
    case Accelerator::SYCL:
      break;
    default:
      throw std::invalid_argument("invalid accelerator");
  }
  switch (request.parallel.halo_transport) {
    case HaloTransport::Auto:
    case HaloTransport::HostStaged:
    case HaloTransport::DeviceDirect:
      break;
    default:
      throw std::invalid_argument("invalid MPI halo transport");
  }
  if (request.derivatives == DerivativeLevel::Hessian) {
    const std::size_t atom_count = request.molecule.atoms.size();
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (atom_count > maximum / 3) {
      throw std::length_error(
          "Hessian Cartesian dimension exceeds the addressable size range");
    }
    const std::size_t degrees = atom_count * 3;
    const std::size_t vector_max = std::vector<double>{}.max_size();
    if (degrees > vector_max ||
        (degrees != 0 && degrees > vector_max / degrees)) {
      throw std::length_error(
          "Hessian storage exceeds the addressable vector size range");
    }
  }
  // These cavity controls are consumed by geometry generation in both serial
  // and distributed paths.  Reject non-finite values consistently even when
  // a caller switches the corresponding feature off, and reject values that
  // would otherwise be silently clamped by the geometry helper.
  require_finite(request.cavity_density_threshold,
                 "cavity_density_threshold");
  require_finite(request.cavity_density_width, "cavity_density_width");
  if (request.use_density_cavity || request.use_density_isosurface) {
    if (request.cavity_density_threshold < 0.0)
      throw std::invalid_argument(
          "cavity_density_threshold must be non-negative");
    if (request.cavity_density_width <= 0.0)
      throw std::invalid_argument("cavity_density_width must be greater than zero");
    if (request.use_density_isosurface &&
        request.density_isosurface_samples == 0)
      throw std::invalid_argument(
          "density_isosurface_samples must be greater than zero");
  }
  require_finite(request.rism_minimum_distance, "rism_minimum_distance");
  if (request.rism_minimum_distance <= 0.0)
    throw std::invalid_argument(
        "rism_minimum_distance must be greater than zero");
  require_nonnegative_finite(request.rism_charge_smearing,
                             "rism_charge_smearing");
  if (!request.reaction_potential_points.empty() &&
      request.model == ModelKind::RISM3D &&
      request.rism_equation != RismEquation::OrnsteinZernike)
    throw std::invalid_argument(
        "RISM reaction potential requires the OrnsteinZernike equation");
  for (const auto &point : request.reaction_potential_points) {
    require_finite(point.x, "reaction query x");
    require_finite(point.y, "reaction query y");
    require_finite(point.z, "reaction query z");
  }
  if (request.molecule.atoms.empty() && request.model != ModelKind::RISM3D) {
    throw std::invalid_argument(
        "continuum models require at least one molecule atom");
  }
  if (request.model != ModelKind::RISM3D &&
      request.surface_points_per_atom == 0) {
    throw std::invalid_argument(
        "surface_points_per_atom must be greater than zero");
  }
  if (request.model != ModelKind::RISM3D &&
      request.continuum_solver == ContinuumSolver::MatrixFree) {
    if (request.continuum_iteration.max_iterations == 0 ||
        request.continuum_iteration.restart == 0)
      throw std::invalid_argument(
          "continuum iteration limit and restart must be positive");
    require_finite(request.continuum_iteration.relative_tolerance,
                   "continuum_iteration.relative_tolerance");
    if (request.continuum_iteration.relative_tolerance <= 0.0 ||
        request.continuum_iteration.relative_tolerance >= 1.0)
      throw std::invalid_argument(
          "continuum iteration relative tolerance must be in (0, 1)");
  }
  if (request.model != ModelKind::RISM3D &&
      request.molecule.atoms.size() > std::numeric_limits<std::size_t>::max() /
          (request.continuum_cavity == ContinuumCavity::SWIG
               ? std::max(request.swig.lebedev_points, request.surface_points_per_atom)
               : request.surface_points_per_atom)) {
    throw std::length_error(
        "surface point count exceeds the addressable size range");
  }
  if (request.model != ModelKind::RISM3D) {
    const std::size_t surface_points =
        request.molecule.atoms.size() *
        (request.continuum_cavity == ContinuumCavity::SWIG
             ? std::max(request.swig.lebedev_points, request.surface_points_per_atom)
             : request.surface_points_per_atom);
    const std::size_t vector_max = std::vector<double>{}.max_size();
    if (surface_points > vector_max) {
      throw std::length_error(
          "surface point storage exceeds the host vector size range");
    }
    if (request.continuum_solver != ContinuumSolver::MatrixFree &&
        surface_points != 0 && surface_points > vector_max / surface_points) {
      throw std::length_error(
          "dense continuum surface matrix exceeds the host vector size range");
    }
  }
  if (request.model == ModelKind::RISM3D) {
    validate_rism_grid_options(request);
    if (request.grid_points == 0) {
      throw std::invalid_argument("grid_points must be greater than zero");
    }
    const std::size_t grid_extent =
        std::max<std::size_t>(request.grid_points, 4);
    const std::size_t vector_max = std::vector<double>{}.max_size();
    if (grid_extent > std::numeric_limits<std::size_t>::max() / grid_extent ||
        grid_extent * grid_extent >
            std::numeric_limits<std::size_t>::max() / grid_extent) {
      throw std::length_error(
          "grid_points^3 exceeds the addressable size range");
    }
    const std::size_t grid_cells = grid_extent * grid_extent * grid_extent;
    if (grid_cells > vector_max) {
      throw std::length_error(
          "grid_points^3 exceeds the host vector size range");
    }
    const std::size_t density_sites =
        std::max<std::size_t>(request.solvent.rism_sites.size(), 1);
    if (density_sites > vector_max / grid_cells) {
      throw std::length_error(
          "RISM site density storage exceeds the host vector size range");
    }
    // Periodic indexing in the reference and Kokkos kernels uses signed
    // deltas around a grid coordinate. Reject dimensions that cannot be
    // represented by that index type before any large allocation occurs.
    if (grid_extent >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::length_error(
          "grid_points exceeds the supported signed index range");
    }
    if (request.max_iterations == 0) {
      throw std::invalid_argument("max_iterations must be greater than zero");
    }
    require_finite(request.grid_spacing, "grid_spacing");
    if (request.grid_spacing <= 0.0) {
      throw std::invalid_argument("grid_spacing must be greater than zero");
    }
    require_finite(request.convergence_threshold, "convergence_threshold");
    if (request.convergence_threshold <= 0.0) {
      throw std::invalid_argument(
          "convergence_threshold must be greater than zero");
    }
    require_finite(request.rism_mixing, "rism_mixing");
    if (request.rism_mixing < 0.0 || request.rism_mixing > 1.0) {
      throw std::invalid_argument("rism_mixing must be in [0, 1]");
    }
    validate_rism_iteration_options(request);
    if (request.rism_long_range_treatment != RismLongRangeTreatment::Disabled &&
        request.rism_long_range_treatment !=
            RismLongRangeTreatment::NeutralSolvent &&
        request.rism_long_range_treatment !=
            RismLongRangeTreatment::IonicSolvent) {
      throw std::invalid_argument("invalid RISM long-range treatment");
    }
    if (request.rism_long_range_treatment != RismLongRangeTreatment::Disabled) {
      if (request.rism_charge_smearing <= 0.0)
        throw std::invalid_argument(
            "rism_charge_smearing must be greater than zero");
      if (request.rism_long_range_treatment ==
              RismLongRangeTreatment::IonicSolvent &&
          request.solvent.rism_inverse_debye_length <= 0.0)
        throw std::invalid_argument("ionic RISM long-range treatment requires "
                                    "a positive inverse Debye length");
    }
    require_finite(request.rism_bulk_density, "rism_bulk_density");
    if (request.rism_bulk_density <= 0.0) {
      throw std::invalid_argument(
          "rism_bulk_density must be greater than zero");
    }
    require_finite(request.rism_correlation_length, "rism_correlation_length");
    if (request.rism_correlation_length <= 0.0) {
      throw std::invalid_argument(
          "rism_correlation_length must be greater than zero");
    }
    require_nonnegative_finite(request.rism_reference_electrostatic_scale,
                               "rism_reference_electrostatic_scale");
  }

  const auto &solvent = request.solvent;
  require_finite(solvent.dielectric, "solvent.dielectric");
  if (solvent.dielectric <= 0.0) {
    throw std::invalid_argument("solvent.dielectric must be greater than zero");
  }
  require_nonnegative_finite(solvent.cosmo_dielectric_offset,
                             "solvent.cosmo_dielectric_offset");
  require_nonnegative_finite(solvent.probe_radius, "solvent.probe_radius");
  require_nonnegative_finite(solvent.smd_probe_radius,
                             "solvent.smd_probe_radius");
  require_nonnegative_finite(solvent.ionic_strength, "solvent.ionic_strength");
  require_nonnegative_finite(solvent.rism_inverse_debye_length,
                             "solvent.rism_inverse_debye_length");
  require_nonnegative_finite(solvent.rism_compressibility,
                             "solvent.rism_compressibility");
  require_nonnegative_finite(solvent.rism_charge_smearing,
                             "solvent.rism_charge_smearing");
  if (request.model == ModelKind::RISM3D &&
      solvent.rism_inverse_debye_length > 1e-7 &&
      request.rism_long_range_treatment != RismLongRangeTreatment::IonicSolvent)
    throw std::invalid_argument(
        "an ionic XVV state requires RismLongRangeTreatment::IonicSolvent");
  require_finite(solvent.temperature, "solvent.temperature");
  if (solvent.temperature <= 0.0) {
    throw std::invalid_argument(
        "solvent.temperature must be greater than zero");
  }
  require_finite(solvent.surface_tension, "solvent.surface_tension");
  require_finite(solvent.dispersion_surface_coefficient,
                 "solvent.dispersion_surface_coefficient");
  require_finite(solvent.repulsion_surface_coefficient,
                 "solvent.repulsion_surface_coefficient");
  require_finite(solvent.smd_refractive_index, "solvent.smd_refractive_index");
  if (solvent.smd_refractive_index <= 0.0) {
    throw std::invalid_argument(
        "solvent.smd_refractive_index must be greater than zero");
  }
  require_finite(solvent.smd_hbond_acidity, "solvent.smd_hbond_acidity");
  require_finite(solvent.smd_hbond_basicity, "solvent.smd_hbond_basicity");
  if (request.model == ModelKind::SMD) {
    if (request.smd_radii_mode != SmdRadiiMode::Intrinsic &&
        request.smd_radii_mode != SmdRadiiMode::AtomProvided)
      throw std::invalid_argument("invalid SMD radii mode");
    // Abraham alpha/beta and the molecular surface tension are physical SMD
    // descriptors whenever the parameterized CDS path is requested.  Check
    // them independently of the cavity-radius mode: AtomProvided still uses
    // alpha/beta in the non-electrostatic coefficients.
    if (solvent.smd_parameterized) {
      require_nonnegative_finite(solvent.smd_hbond_acidity,
                                 "SMD solvent acidity");
      require_nonnegative_finite(solvent.smd_hbond_basicity,
                                 "SMD solvent basicity");
      require_nonnegative_finite(solvent.smd_macroscopic_surface_tension,
                                 "SMD macroscopic surface tension");
      if (solvent.smd_macroscopic_surface_tension <= 0.0)
        throw std::invalid_argument(
            "SMD macroscopic surface tension must be greater than zero");
    }
  }
  require_nonnegative_finite(solvent.smd_aromaticity,
                             "solvent.smd_aromaticity");
  require_nonnegative_finite(solvent.smd_halogenicity,
                             "solvent.smd_halogenicity");
  require_finite(solvent.smd_macroscopic_surface_tension,
                 "solvent.smd_macroscopic_surface_tension");
  if (request.model == ModelKind::SMD && solvent.smd_parameterized) {
    // Minnesota f/y are fractions of non-hydrogenic solvent atoms.  Values
    // outside [0,1] produce extrapolated CSSIGM corrections and indicate a
    // malformed descriptor rather than a supported custom solvent.
    if (solvent.smd_aromaticity > 1.0 || solvent.smd_halogenicity > 1.0)
      throw std::invalid_argument(
          "SMD aromaticity and halogenicity must be in [0, 1]");
  }

  for (const auto &atom : request.molecule.atoms) {
    if (atom.atomic_number < 0 || atom.atomic_number > 118) {
      throw std::invalid_argument("atom.atomic_number must be in [0, 118]");
    }
    if (request.model == ModelKind::SMD && solvent.smd_parameterized &&
        request.smd_radii_mode == SmdRadiiMode::Intrinsic &&
        atom.atomic_number == 0)
      throw std::invalid_argument(
          "intrinsic SMD radii require positive atomic numbers");
    require_finite(atom.charge, "atom.charge");
    require_finite(atom.radius, "atom.radius");
    if (atom.radius <= 0.0) {
      throw std::invalid_argument("atom.radius must be greater than zero");
    }
    require_finite(atom.position.x, "atom.position.x");
    require_finite(atom.position.y, "atom.position.y");
    require_finite(atom.position.z, "atom.position.z");
    require_nonnegative_finite(atom.rism_lj_sigma, "atom.rism_lj_sigma");
    require_nonnegative_finite(atom.rism_lj_epsilon, "atom.rism_lj_epsilon");
    if (atom.rism_lj_epsilon > 0.0 && atom.rism_lj_sigma == 0.0)
      throw std::invalid_argument(
          "positive atom RISM LJ epsilon requires positive sigma");
  }
  for (const auto &bond : request.molecule.bonds) {
    if (bond.first >= request.molecule.atoms.size() ||
        bond.second >= request.molecule.atoms.size() ||
        bond.first == bond.second) {
      throw std::invalid_argument(
          "molecule bond indices must reference two distinct atoms");
    }
    if (bond.order == 0) {
      throw std::invalid_argument(
          "molecule bond order must be greater than zero");
    }
  }
  for (const auto &source : request.electrostatic_sources) {
    require_finite(source.charge, "electrostatic source charge");
    require_finite(source.position.x, "electrostatic source x");
    require_finite(source.position.y, "electrostatic source y");
    require_finite(source.position.z, "electrostatic source z");
  }
  for (const auto &point : request.electron_density) {
    require_nonnegative_finite(point.density, "electron density");
    require_nonnegative_finite(point.weight, "electron density weight");
    require_finite(point.position.x, "electron density x");
    require_finite(point.position.y, "electron density y");
    require_finite(point.position.z, "electron density z");
  }
  const std::size_t source_count = electrostatic_source_count(request);
  const std::size_t vector_max = std::vector<double>{}.max_size();
  if (source_count > vector_max) {
    throw std::length_error(
        "electrostatic source count exceeds the host vector size range");
  }
  if (request.model == ModelKind::RISM3D) {
    const auto site_count = solvent.rism_sites.size();
    const auto validate_site_metadata = [site_count](
        const std::vector<double> &values, const char *name) {
      if (!values.empty() && values.size() != site_count)
        throw std::invalid_argument(std::string(name) +
                                    " must contain one value per RISM site");
      for (double value : values) require_finite(value, name);
    };
    validate_site_metadata(solvent.rism_background_correction,
                           "solvent.rism_background_correction");
    validate_site_metadata(solvent.rism_delhv0, "solvent.rism_delhv0");
    validate_site_metadata(solvent.rism_delhv0_dt, "solvent.rism_delhv0_dt");
    validate_site_metadata(solvent.rism_species_charges,
                           "solvent.rism_species_charges");
    if (request.rism_apply_xvv_k0_correction &&
        !solvent.rism_background_correction.empty() &&
        solvent.rism_background_correction.size() != site_count)
      throw std::invalid_argument(
          "XVV background correction must contain one value per RISM site");
    if (request.rism_apply_xvv_k0_correction &&
        !solvent.rism_delhv0.empty() &&
        solvent.rism_species_charges.size() != site_count)
      throw std::invalid_argument(
          "DELHV0 correction requires one parent species charge per RISM site");
    for (const auto &site : solvent.rism_sites) {
      require_nonnegative_finite(site.lj_sigma, "RISM site lj_sigma");
      require_nonnegative_finite(site.lj_epsilon, "RISM site lj_epsilon");
      if (site.lj_epsilon > 0.0 && site.lj_sigma == 0.0)
        throw std::invalid_argument(
            "positive RISM site LJ epsilon requires positive sigma");
      require_finite(site.charge, "RISM site charge");
      require_finite(site.bulk_density, "RISM site bulk_density");
      if (site.bulk_density <= 0.0) {
        throw std::invalid_argument(
            "RISM site bulk_density must be greater than zero");
      }
      require_finite(site.correlation_length, "RISM site correlation_length");
      if (site.correlation_length <= 0.0) {
        throw std::invalid_argument(
            "RISM site correlation_length must be greater than zero");
      }
    }
    if (solvent.rism_sites.empty() &&
        (!solvent.rism_direct_correlation.empty() ||
         !solvent.rism_site_convolution_kernels.empty())) {
      throw std::invalid_argument(
          "RISM site kernels require at least one RISM site");
    }
  } else if (request.rism_apply_xvv_k0_correction) {
    throw std::invalid_argument(
        "XVV k=0 correction requires the RISM3D model");
  }

  const auto &parallel = request.parallel;
  if (parallel.tile_size == 0) {
    throw std::invalid_argument("parallel.tile_size must be greater than zero");
  }
  if (parallel.device_id < -1) {
    throw std::invalid_argument(
        "parallel.device_id must be -1 or a non-negative device index");
  }
  if (parallel.threads_per_rank == 0 || parallel.threads_per_rank < -1) {
    throw std::invalid_argument(
        "parallel.threads_per_rank must be -1 or greater than zero");
  }
  if (parallel.world_size <= 0 || parallel.rank < 0 ||
      parallel.rank >= parallel.world_size) {
    throw std::invalid_argument("parallel rank must be in [0, world_size)");
  }
}

} // namespace libsolvent
