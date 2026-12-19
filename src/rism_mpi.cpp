#include "libsolvent/rism.hpp"
#include "libsolvent/partition.hpp"
#include "libsolvent/validation.hpp"
#include "reaction_potential.hpp"
#include "rism_oz_internal.hpp"
#include "hessian.hpp"
#include "solvation_operation.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent {
#ifdef LIBSOLVENT_HAS_MPI
#ifdef LIBSOLVENT_HAS_KOKKOS
SolvationResult solve_rism3d_mpi_kokkos(const SolvationRequest& request);
SolvationResult solve_rism3d_mpi_kokkos_multisite(const SolvationRequest& request);
#endif
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED
SolvationResult solve_rism3d_mpi_kokkos_fft(const SolvationRequest& request);
#endif
namespace {
// A ReferenceFunctional Hessian or finite-difference gradient evaluates many
// displaced requests through this translation unit.  The physical request
// and dispatch controls stay fixed, so keep the startup agreement active for
// that one outer solve and avoid repeating MPI_MIN/MAX and fingerprints for
// every displacement.
thread_local bool reference_request_agreed = false;

class ReferenceAgreementScope final {
  bool previous_;

public:
  explicit ReferenceAgreementScope(bool agreed)
      : previous_(reference_request_agreed) {
    reference_request_agreed = agreed;
  }
  ~ReferenceAgreementScope() { reference_request_agreed = previous_; }
};

struct LocalGrid {
  std::size_t n{0};
  std::size_t local_z{0};
  std::size_t z_begin{0};
  std::vector<double> density;
  std::vector<double> next;
  std::size_t index(std::size_t x, std::size_t y, std::size_t z) const { return (z*n + y)*n + x; }
};

struct HaloExchange {
  MPI_Request requests[4]{MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  bool active{false};
};

void begin_halo_exchange(LocalGrid& grid, int rank, int world, HaloExchange& exchange);
void finish_halo_exchange(HaloExchange& exchange);

double mpi_closure_derivative(double argument, RismClosure closure) {
  if (argument <= -50.0 || argument >= 50.0) return 0.0;
  if (closure == RismClosure::HNC) return std::exp(argument);
  return argument < 0.0 ? std::exp(argument) : 1.0;
}

std::vector<Vec3> distributed_rism_gradient(const SolvationRequest& request,
                                             const SolvationResult& local_result) {
  if (request.derivatives == DerivativeLevel::Energy ||
      local_result.global_grid_points == 0) {
    return {};
  }
  std::vector<Vec3> gradient(request.molecule.atoms.size());
  // Explicit ESP sources are independent inputs. Their coordinates do not
  // follow the molecular atoms, so the atom-coordinate response is zero.
  if (!request.electrostatic_sources.empty() || request.rism_mixing <= 0.0 ||
      request.molecule.atoms.empty()) {
    return gradient;
  }

  int rank = 0;
  int world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  const std::size_t n = local_result.global_grid_points;
  const std::size_t plane = n * n;
  const std::size_t site_count = std::max<std::size_t>(request.solvent.rism_sites.size(), 1);
  const std::size_t local_z = local_result.grid_z_extent;
  if (local_result.solvent_density.size() != site_count * local_z * plane) {
    throw std::runtime_error("MPI RISM gradient received an inconsistent local density");
  }
  const std::size_t z_begin = local_result.grid_z_begin;
  const double h = std::max(request.grid_spacing, 1e-3);
  const double center = 0.5 * static_cast<double>(n - 1) * h;
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const auto index = [n](std::size_t x, std::size_t y, std::size_t z) {
    return (z * n + y) * n + x;
  };
  const auto neighbour = [n](std::size_t i, int delta) {
    if (n == 0) return std::size_t{0};
    if (delta == 0) return i % n;
    const std::size_t magnitude = delta < 0
        ? static_cast<std::size_t>(-(delta + 1)) + 1
        : static_cast<std::size_t>(delta);
    const std::size_t offset = magnitude % n;
    if (delta < 0)
      return offset <= i ? i - offset : n - (offset - i);
    return offset < n - i ? i + offset : offset - (n - i);
  };
  struct Source { Vec3 position; double charge; };
  std::vector<Source> sources;
  sources.reserve(electrostatic_source_count(request));
  for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
    sources.push_back({position, charge});
  });
  std::vector<double> atom_source_charge(request.molecule.atoms.size(), 0.0);
  for (std::size_t atom = 0; atom < request.molecule.atoms.size(); ++atom) {
    atom_source_charge[atom] = request.electron_density.empty()
        ? request.molecule.atoms[atom].charge
        : static_cast<double>(request.molecule.atoms[atom].atomic_number);
  }
  std::vector<double> local_gradient(3 * request.molecule.atoms.size(), 0.0);

  for (std::size_t site = 0; site < site_count; ++site) {
    const bool multisite = !request.solvent.rism_sites.empty();
    const double bulk = multisite
        ? std::max(request.solvent.rism_sites[site].bulk_density, 1e-12)
        : std::max(request.rism_bulk_density, 1e-12);
    const double site_charge = multisite ? request.solvent.rism_sites[site].charge : 1.0;
    const double correlation_length = multisite
        ? std::max(request.solvent.rism_sites[site].correlation_length, h)
        : std::max(request.rism_correlation_length, h);
    const double correlation_weight =
        std::exp(-(h * h) / (2.0 * correlation_length * correlation_length)) / 6.0;
    const std::size_t site_offset = site * local_z * plane;
    LocalGrid density{n, local_z, z_begin,
                      std::vector<double>(plane * (local_z + 2), bulk),
                      std::vector<double>(plane * (local_z + 2), bulk)};
    for (std::size_t z = 0; z < local_z; ++z) {
      std::copy(local_result.solvent_density.begin() + static_cast<std::ptrdiff_t>(site_offset + z * plane),
                local_result.solvent_density.begin() + static_cast<std::ptrdiff_t>(site_offset + (z + 1) * plane),
                density.density.begin() + static_cast<std::ptrdiff_t>(density.index(0, 0, z + 1)));
    }
    HaloExchange density_halo;
    begin_halo_exchange(density, rank, world, density_halo);
    finish_halo_exchange(density_halo);

    LocalGrid slope{n, local_z, z_begin,
                    std::vector<double>(plane * (local_z + 2), 0.0),
                    std::vector<double>(plane * (local_z + 2), 0.0)};
    std::vector<double> potential(plane * (local_z + 2), 0.0);
    for (std::size_t z = 1; z <= local_z; ++z) {
      const std::size_t global_z = z_begin + z - 1;
      for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
          const std::size_t k = density.index(x, y, z);
          const Vec3 point{static_cast<double>(x) * h - center,
                           static_cast<double>(y) * h - center,
                           static_cast<double>(global_z) * h - center};
          double value = 0.0;
          for (const auto& source : sources) {
            const double radius = std::max(norm(point - source.position), 0.5 * h);
            value += source.charge / radius;
          }
          potential[k] = value;
          const double neighbour_excess =
              (density.density[density.index(neighbour(x, -1), y, z)] +
               density.density[density.index(neighbour(x, 1), y, z)] +
               density.density[density.index(x, neighbour(y, -1), z)] +
               density.density[density.index(x, neighbour(y, 1), z)] +
               density.density[density.index(x, y, z - 1)] +
               density.density[density.index(x, y, z + 1)] - 6.0 * bulk) / bulk;
          const double argument = -request.rism_reference_electrostatic_scale * (site_charge * value) * (site_charge * value) +
                                  correlation_weight * neighbour_excess;
          slope.density[k] = mpi_closure_derivative(std::clamp(argument, -50.0, 50.0),
                                                    request.rism_closure);
        }
      }
    }
    HaloExchange slope_halo;
    begin_halo_exchange(slope, rank, world, slope_halo);
    finish_halo_exchange(slope_halo);

    LocalGrid adjoint{n, local_z, z_begin,
                      std::vector<double>(plane * (local_z + 2), 0.0),
                      std::vector<double>(plane * (local_z + 2), 0.0)};
    const double rhs = 0.5 * h * h * h;
    const std::size_t adjoint_limit = std::max<std::size_t>(request.max_iterations * 4, 200);
    for (std::size_t iteration = 0; iteration < adjoint_limit; ++iteration) {
      HaloExchange adjoint_halo;
      begin_halo_exchange(adjoint, rank, world, adjoint_halo);
      finish_halo_exchange(adjoint_halo);
      double local_change = 0.0;
      for (std::size_t z = 1; z <= local_z; ++z) {
        for (std::size_t y = 0; y < n; ++y) {
          for (std::size_t x = 0; x < n; ++x) {
            const std::size_t k = adjoint.index(x, y, z);
            const auto neighbour_term = [&](std::size_t nx, std::size_t ny, std::size_t nz) {
              const std::size_t neighbour_k = adjoint.index(nx, ny, nz);
              return mixing * correlation_weight * slope.density[neighbour_k] *
                     adjoint.density[neighbour_k];
            };
            const double value = rhs + (1.0 - mixing) * adjoint.density[k] +
                neighbour_term(neighbour(x, -1), y, z) +
                neighbour_term(neighbour(x, 1), y, z) +
                neighbour_term(x, neighbour(y, -1), z) +
                neighbour_term(x, neighbour(y, 1), z) +
                neighbour_term(x, y, z - 1) +
                neighbour_term(x, y, z + 1);
            adjoint.next[k] = value;
            local_change = std::max(local_change, std::abs(value - adjoint.density[k]));
          }
        }
      }
      double global_change = 0.0;
      MPI_Allreduce(&local_change, &global_change, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      adjoint.density.swap(adjoint.next);
      if (global_change < std::max(request.convergence_threshold * rhs, 1e-14)) break;
    }

    for (std::size_t atom = 0; atom < request.molecule.atoms.size(); ++atom) {
      const double charge = atom_source_charge[atom];
      if (charge == 0.0) continue;
      for (std::size_t z = 1; z <= local_z; ++z) {
        const std::size_t global_z = z_begin + z - 1;
        for (std::size_t y = 0; y < n; ++y) {
          for (std::size_t x = 0; x < n; ++x) {
            const std::size_t k = adjoint.index(x, y, z);
            const Vec3 point{static_cast<double>(x) * h - center,
                             static_cast<double>(y) * h - center,
                             static_cast<double>(global_z) * h - center};
            const Vec3 displacement = point - request.molecule.atoms[atom].position;
            const double radius = norm(displacement);
            if (radius <= 0.5 * h) continue;
            const Vec3 dpotential = displacement * (charge / (radius * radius * radius));
            const double d_update = mixing * bulk * slope.density[k] *
                                    (-(2.0 * request.rism_reference_electrostatic_scale) * site_charge * site_charge * potential[k]);
            const double scale = adjoint.density[k] * d_update;
            local_gradient[3 * atom] += scale * dpotential.x;
            local_gradient[3 * atom + 1] += scale * dpotential.y;
            local_gradient[3 * atom + 2] += scale * dpotential.z;
          }
        }
      }
    }
  }
  std::vector<double> global_gradient(local_gradient.size(), 0.0);
  if (local_gradient.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("MPI RISM gradient exceeds MPI int count limit");
  }
  MPI_Allreduce(local_gradient.data(), global_gradient.data(),
                static_cast<int>(local_gradient.size()), MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  for (std::size_t atom = 0; atom < gradient.size(); ++atom) {
    gradient[atom] = {global_gradient[3 * atom], global_gradient[3 * atom + 1],
                      global_gradient[3 * atom + 2]};
  }
  return gradient;
}

std::vector<double> distributed_rism_hessian(const SolvationRequest& request,
                                             double step = 2e-4) {
  const std::size_t degrees = request.molecule.atoms.size() * 3;
  std::vector<double> hessian(degrees * degrees, 0.0);
  const auto coordinate = [](Vec3& position, std::size_t axis) -> double& {
    return axis == 0 ? position.x : axis == 1 ? position.y : position.z;
  };
  const auto component = [](const Vec3& value, std::size_t axis) {
    return axis == 0 ? value.x : axis == 1 ? value.y : value.z;
  };
  for (std::size_t column = 0; column < degrees; ++column) {
    auto plus = request;
    auto minus = request;
    plus.derivatives = DerivativeLevel::Gradient;
    minus.derivatives = DerivativeLevel::Gradient;
    // Reaction-potential samples are exported for the base geometry only.
    // Displaced gradient solves need only forces; clearing the queries avoids
    // repeating the distributed grid sampling for every Hessian column.
    plus.reaction_potential_points.clear();
    minus.reaction_potential_points.clear();
    const std::size_t atom = column / 3;
    const std::size_t axis = column % 3;
    const double original = coordinate(plus.molecule.atoms[atom].position, axis);
    coordinate(plus.molecule.atoms[atom].position, axis) += step;
    coordinate(minus.molecule.atoms[atom].position, axis) -= step;
    const double positive = coordinate(plus.molecule.atoms[atom].position, axis);
    const double negative = coordinate(minus.molecule.atoms[atom].position, axis);
    if (!std::isfinite(original) || !std::isfinite(positive) ||
        !std::isfinite(negative) || positive <= original || negative >= original)
      throw std::invalid_argument(
          "MPI RISM Hessian displacement is not representable");
    const auto plus_gradient = solve_rism3d_mpi(plus).gradient;
    const auto minus_gradient = solve_rism3d_mpi(minus).gradient;
    for (std::size_t row = 0; row < degrees; ++row) {
      hessian[row * degrees + column] =
          (component(plus_gradient[row / 3], row % 3) -
           component(minus_gradient[row / 3], row % 3)) / (2.0 * step);
    }
  }
  detail::symmetrize_hessian(hessian, degrees);
  return hessian;
}

std::vector<Vec3> distributed_rism_finite_difference_gradient(
    const SolvationRequest& request, double step = 1e-4) {
  std::vector<Vec3> gradient(request.molecule.atoms.size());
  const auto coordinate = [](Vec3& position, std::size_t axis) -> double& {
    return axis == 0 ? position.x : axis == 1 ? position.y : position.z;
  };
  for (std::size_t atom = 0; atom < request.molecule.atoms.size(); ++atom) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      auto plus = request;
      auto minus = request;
      plus.derivatives = DerivativeLevel::Energy;
      minus.derivatives = DerivativeLevel::Energy;
      // Numerical energy differences do not consume reaction samples.  Keep
      // the displacement loop free of that extra collective work.
      plus.reaction_potential_points.clear();
      minus.reaction_potential_points.clear();
      const double original = coordinate(plus.molecule.atoms[atom].position, axis);
      coordinate(plus.molecule.atoms[atom].position, axis) += step;
      coordinate(minus.molecule.atoms[atom].position, axis) -= step;
      const double positive = coordinate(plus.molecule.atoms[atom].position, axis);
      const double negative = coordinate(minus.molecule.atoms[atom].position, axis);
      if (!std::isfinite(original) || !std::isfinite(positive) ||
          !std::isfinite(negative) || positive <= original || negative >= original)
        throw std::invalid_argument(
            "MPI RISM finite-difference displacement is not representable");
      const double value = (solve_rism3d_mpi(plus).energy -
                            solve_rism3d_mpi(minus).energy) / (2.0 * step);
      if (axis == 0) gradient[atom].x = value;
      else if (axis == 1) gradient[atom].y = value;
      else gradient[atom].z = value;
    }
  }
  return gradient;
}

void agree_reference_control(const SolvationRequest& request) {
  const unsigned long long controls[21] = {
      static_cast<unsigned long long>(std::max<std::size_t>(request.grid_points, 4)),
      static_cast<unsigned long long>(request.solvent.rism_sites.size()),
      static_cast<unsigned long long>(request.molecule.atoms.size()),
      static_cast<unsigned long long>(request.molecule.bonds.size()),
      static_cast<unsigned long long>(electrostatic_source_count(request)),
      static_cast<unsigned long long>(request.electron_density.size()),
      static_cast<unsigned long long>(request.electrostatic_sources.size()),
      static_cast<unsigned long long>(request.max_iterations),
      static_cast<unsigned long long>(request.surface_points_per_atom),
      static_cast<unsigned long long>(request.solvent.rism_direct_correlation.size()),
      static_cast<unsigned long long>(request.solvent.rism_convolution_kernel.size()),
      static_cast<unsigned long long>(request.solvent.rism_site_convolution_kernels.size()),
      static_cast<unsigned long long>(request.rism_iteration.history),
      static_cast<unsigned long long>(request.rism_iteration.warmup),
      static_cast<unsigned long long>(request.parallel.tile_size),
      static_cast<unsigned long long>(request.model),
      static_cast<unsigned long long>(request.derivatives),
      static_cast<unsigned long long>(request.rism_closure),
      static_cast<unsigned long long>(request.rism_equation),
      static_cast<unsigned long long>(request.rism_iteration.acceleration),
      static_cast<unsigned long long>(request.rism_long_range_treatment)};
  unsigned long long smallest[21]{}, largest[21]{};
  MPI_Allreduce(controls, smallest, 21, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(controls, largest, 21, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                MPI_COMM_WORLD);
  for (int i = 0; i < 21; ++i) {
    if (smallest[i] != largest[i])
      throw std::invalid_argument(
          "Reference RISM MPI ranks disagree on dimensions, inputs or dispatch controls");
  }

  const unsigned long long metadata_sizes[4] = {
      request.solvent.rism_background_correction.size(),
      request.solvent.rism_delhv0.size(), request.solvent.rism_delhv0_dt.size(),
      request.solvent.rism_species_charges.size()};
  unsigned long long smallest_metadata[4]{}, largest_metadata[4]{};
  MPI_Allreduce(metadata_sizes, smallest_metadata, 4, MPI_UNSIGNED_LONG_LONG,
                MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(metadata_sizes, largest_metadata, 4, MPI_UNSIGNED_LONG_LONG,
                MPI_MAX, MPI_COMM_WORLD);
  for (int i = 0; i < 4; ++i) {
    if (smallest_metadata[i] != largest_metadata[i])
      throw std::invalid_argument(
          "Reference RISM MPI ranks disagree on XVV metadata layout");
  }

  const bool diis = request.uses_rism_diis();
  const double parameters[23] = {
      request.grid_spacing,
      request.convergence_threshold,
      request.rism_mixing,
      request.rism_bulk_density,
      request.rism_correlation_length,
      request.rism_reference_electrostatic_scale,
      request.rism_minimum_distance,
      request.solvent.temperature,
      request.solvent.dielectric,
      request.solvent.probe_radius,
      request.solvent.surface_tension,
      request.solvent.rism_inverse_debye_length,
      request.rism_charge_smearing,
      request.rism_grid_center.x,
      request.rism_grid_center.y,
      request.rism_grid_center.z,
      diis ? request.rism_iteration.regularization : 0.0,
      diis ? request.rism_iteration.coefficient_limit : 0.0,
      diis ? request.rism_iteration.restart_factor : 0.0,
      request.solvent.cosmo_dielectric_offset,
      request.solvent.rism_compressibility,
      request.solvent.rism_charge_smearing,
      request.solvent.ionic_strength};
  bool finite = true;
  for (double value : parameters) finite = finite && std::isfinite(value);
  finite = finite && std::isfinite(request.rism_charge_smearing) &&
           std::isfinite(request.rism_bulk_density) &&
           std::isfinite(request.rism_correlation_length) &&
           std::isfinite(request.solvent.ionic_strength) &&
           std::isfinite(request.solvent.rism_compressibility) &&
           std::isfinite(request.solvent.rism_charge_smearing);
  for (const auto &atom : request.molecule.atoms) {
    finite = finite && std::isfinite(atom.charge) && std::isfinite(atom.radius) &&
             std::isfinite(atom.position.x) && std::isfinite(atom.position.y) &&
             std::isfinite(atom.position.z) && std::isfinite(atom.rism_lj_sigma) &&
             std::isfinite(atom.rism_lj_epsilon);
  }
  for (const auto &site : request.solvent.rism_sites) {
    finite = finite && std::isfinite(site.charge) &&
             std::isfinite(site.bulk_density) &&
             std::isfinite(site.correlation_length) &&
             std::isfinite(site.lj_sigma) && std::isfinite(site.lj_epsilon);
  }
  for_each_electrostatic_source(
      request, [&](const Vec3 &position, double charge) {
        finite = finite && std::isfinite(position.x) &&
                 std::isfinite(position.y) && std::isfinite(position.z) &&
                 std::isfinite(charge);
      });
  for (const auto &point : request.electron_density) {
    finite = finite && std::isfinite(point.position.x) &&
             std::isfinite(point.position.y) && std::isfinite(point.position.z) &&
             std::isfinite(point.density) && std::isfinite(point.weight);
  }
  const auto check_finite_values = [&](const std::vector<double> &values) {
    for (double value : values) finite = finite && std::isfinite(value);
  };
  check_finite_values(request.solvent.rism_background_correction);
  check_finite_values(request.solvent.rism_delhv0);
  check_finite_values(request.solvent.rism_delhv0_dt);
  check_finite_values(request.solvent.rism_species_charges);
  check_finite_values(request.solvent.rism_direct_correlation);
  check_finite_values(request.solvent.rism_convolution_kernel);
  check_finite_values(request.solvent.rism_site_convolution_kernels);
  check_finite_values(request.solvent.rism_bulk_susceptibility);
  check_finite_values(request.solvent.rism_bulk_susceptibility_local);
  check_finite_values(request.solvent.rism_radial_susceptibility.values);
  int finite_status = finite ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &finite_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!finite_status)
    throw std::invalid_argument(
        "Reference RISM MPI request contains non-finite physical data on a rank");
  double minimum[23]{}, maximum[23]{};
  MPI_Allreduce(parameters, minimum, 23, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(parameters, maximum, 23, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  for (int i = 0; i < 23; ++i) {
    if (minimum[i] != maximum[i])
      throw std::invalid_argument(
          "Reference RISM MPI ranks disagree on physical or convergence settings");
  }

  static_assert(sizeof(double) == sizeof(std::uint64_t) &&
                std::numeric_limits<double>::is_iec559);
  std::uint64_t fingerprint = UINT64_C(14695981039346656037);
  auto word = [&](std::uint64_t value) {
    fingerprint = (fingerprint ^ value) * UINT64_C(1099511628211);
  };
  auto scalar = [&](double value) {
    word(value == 0.0 ? 0 : std::bit_cast<std::uint64_t>(value));
  };
  auto size = [&](std::size_t value) {
    word(static_cast<std::uint64_t>(value));
  };
  word(static_cast<std::uint64_t>(request.parallel.backend));
  word(static_cast<std::uint64_t>(request.parallel.accelerator));
  word(static_cast<std::uint64_t>(request.parallel.halo_transport));
  word(request.parallel.deterministic ? 1 : 0);
  word(request.parallel.distributed_fft ? 1 : 0);
  word(request.use_density_cavity ? 1 : 0);
  word(request.use_density_isosurface ? 1 : 0);
  word(request.rism_apply_xvv_k0_correction ? 1 : 0);
  word(request.rism_iteration.stationary_energy ? 1 : 0);
  scalar(request.rism_reference_electrostatic_scale);
  word(!request.electrostatic_sources.empty() ? 2
       : !request.electron_density.empty()    ? 1
                                              : 0);
  for (const auto& atom : request.molecule.atoms) {
    word(static_cast<std::uint64_t>(atom.atomic_number));
    scalar(atom.charge);
    scalar(atom.radius);
    scalar(atom.position.x);
    scalar(atom.position.y);
    scalar(atom.position.z);
    scalar(atom.rism_lj_sigma);
    scalar(atom.rism_lj_epsilon);
  }
  for (const auto& bond : request.molecule.bonds) {
    size(bond.first);
    size(bond.second);
    word(static_cast<std::uint64_t>(bond.order));
  }
  for_each_electrostatic_source(request,
                                [&](const Vec3& position, double charge) {
                                  scalar(position.x);
                                  scalar(position.y);
                                  scalar(position.z);
                                  scalar(charge);
                                });
  for (const auto& point : request.electron_density) {
    scalar(point.position.x);
    scalar(point.position.y);
    scalar(point.position.z);
    scalar(point.density);
    scalar(point.weight);
  }
  for (const auto& point : request.reaction_potential_points) {
    scalar(point.x);
    scalar(point.y);
    scalar(point.z);
  }
  for (const auto& site : request.solvent.rism_sites) {
    word(static_cast<std::uint64_t>(site.name.size()));
    for (unsigned char character : site.name) word(character);
    scalar(site.charge);
    scalar(site.bulk_density);
    scalar(site.correlation_length);
    scalar(site.lj_sigma);
    scalar(site.lj_epsilon);
  }
  const auto fingerprint_values = [&](const std::vector<double> &values) {
    size(values.size());
    for (double value : values) scalar(value);
  };
  fingerprint_values(request.solvent.rism_background_correction);
  fingerprint_values(request.solvent.rism_delhv0);
  fingerprint_values(request.solvent.rism_delhv0_dt);
  fingerprint_values(request.solvent.rism_species_charges);
  fingerprint_values(request.solvent.rism_bulk_susceptibility);
  fingerprint_values(request.solvent.rism_bulk_susceptibility_local);
  word(request.solvent.rism_radial_susceptibility.sample_count);
  scalar(request.solvent.rism_radial_susceptibility.wave_number_spacing);
  fingerprint_values(request.solvent.rism_radial_susceptibility.values);
  for (double value : request.solvent.rism_direct_correlation) scalar(value);
  for (double value : request.solvent.rism_convolution_kernel) scalar(value);
  for (double value : request.solvent.rism_site_convolution_kernels) scalar(value);
  std::uint64_t smallest_fingerprint = 0, largest_fingerprint = 0;
  MPI_Allreduce(&fingerprint, &smallest_fingerprint, 1, MPI_UINT64_T, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&fingerprint, &largest_fingerprint, 1, MPI_UINT64_T, MPI_MAX,
                MPI_COMM_WORLD);
  if (smallest_fingerprint != largest_fingerprint)
    throw std::invalid_argument(
        "Reference RISM MPI ranks disagree on molecular, solvent or kernel data");
}

void agree_reference_validity(const SolvationRequest& request) {
  int rank = 0, world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  std::array<char, 4097> message{};
  int valid = 1;
  try {
    validate_request(request);
    validate_parallel_backend(request.parallel);
    validate_rism_request(request);
  } catch (const std::exception& exception) {
    valid = 0;
    std::strncpy(message.data(), exception.what(), message.size() - 1);
  } catch (...) {
    valid = 0;
    std::strcpy(message.data(), "unknown reference RISM request validation error");
  }
  const int candidate = valid ? world : rank;
  int first_failure = world;
  MPI_Allreduce(&candidate, &first_failure, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (first_failure != world) {
    int length = rank == first_failure
                     ? static_cast<int>(std::strlen(message.data()))
                     : 0;
    MPI_Bcast(&length, 1, MPI_INT, first_failure, MPI_COMM_WORLD);
    MPI_Bcast(message.data(), length, MPI_CHAR, first_failure,
              MPI_COMM_WORLD);
    throw std::invalid_argument(
        std::string("Reference RISM MPI request validation failed: ") +
        message.data());
  }
}

void agree_reference_runtime(const SolvationRequest& request) {
  const int local_kokkos = use_kokkos(request.parallel) ? 1 : 0;
  // MPMD binaries can select different Kokkos execution spaces, but must
  // enter the same stencil or distributed FFT communication protocol. A
  // request flag alone cannot establish this when build features differ.
  int local_fft = 0;
#if defined(LIBSOLVENT_HAS_KOKKOS) && defined(LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED)
  local_fft = local_kokkos && request.parallel.distributed_fft ? 1 : 0;
#endif
  const int controls[2] = {local_kokkos, local_fft};
  int smallest[2]{}, largest[2]{};
  MPI_Allreduce(controls, smallest, 2, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(controls, largest, 2, MPI_INT, MPI_MAX,
                MPI_COMM_WORLD);
  if (smallest[0] != largest[0])
    throw std::invalid_argument(
        "Reference RISM MPI ranks disagree on the initialized execution space");
  if (smallest[1] != largest[1])
    throw std::invalid_argument(
        "Reference RISM MPI ranks disagree on the active distributed FFT protocol");
}

void begin_halo_exchange(LocalGrid& grid, int rank, int world, HaloExchange& exchange) {
  const std::size_t plane = grid.n * grid.n;
  const int previous = (rank + world - 1) % world;
  const int next_rank = (rank + 1) % world;
  if (world == 1) {
    for (std::size_t k = 0; k < plane; ++k) {
      grid.density[k] = grid.density[grid.index(0, 0, grid.local_z) + k];
      grid.density[grid.index(0, 0, grid.local_z + 1) + k] = grid.density[grid.index(0, 0, 1) + k];
    }
    return;
  }
  if (plane > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("MPI halo plane exceeds the MPI int count limit");
  }
  MPI_Irecv(grid.density.data() + grid.index(0, 0, grid.local_z + 1), static_cast<int>(plane), MPI_DOUBLE, next_rank, 701,
            MPI_COMM_WORLD, &exchange.requests[0]);
  MPI_Isend(grid.density.data() + grid.index(0, 0, 1), static_cast<int>(plane), MPI_DOUBLE, previous, 701,
            MPI_COMM_WORLD, &exchange.requests[1]);
  MPI_Irecv(grid.density.data() + grid.index(0, 0, 0), static_cast<int>(plane), MPI_DOUBLE, previous, 702,
            MPI_COMM_WORLD, &exchange.requests[2]);
  MPI_Isend(grid.density.data() + grid.index(0, 0, grid.local_z), static_cast<int>(plane), MPI_DOUBLE, next_rank, 702,
            MPI_COMM_WORLD, &exchange.requests[3]);
  exchange.active = true;
}

void finish_halo_exchange(HaloExchange& exchange) {
  if (!exchange.active) return;
  MPI_Waitall(4, exchange.requests, MPI_STATUSES_IGNORE);
  exchange.active = false;
}

double external_potential(const SolvationRequest& request, const Vec3& point) {
  double potential = 0.0;
  for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
    const double dx = point.x-position.x, dy = point.y-position.y, dz = point.z-position.z;
    const double radius = std::max(std::sqrt(dx*dx + dy*dy + dz*dz), 0.5*request.grid_spacing);
    potential += charge / radius;
  });
  return potential;
}

SolvationResult solve_rism3d_mpi_multisite(const SolvationRequest& request) {
  int initialized = 0; MPI_Initialized(&initialized);
  if (!initialized) throw std::runtime_error("MPI backend requires MPI_Init before solve()");
  int rank = 0, world = 1; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &world);
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const auto tile = partition_z_slab(n, 1, rank, world);
  const std::size_t site_count = request.solvent.rism_sites.size();
  const std::size_t plane = n*n;
  const std::size_t local_planes = tile.interior_z + 2;
  const std::size_t vector_max = std::vector<double>().max_size();
  bool layout_valid = local_planes >= tile.interior_z &&
                      (plane == 0 || local_planes <= vector_max / plane);
  const std::size_t local_cells = layout_valid ? plane * local_planes : 0;
  layout_valid = layout_valid && local_cells <= vector_max &&
                 (site_count == 0 || local_cells <= vector_max / site_count);
  int layout_status = layout_valid ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!layout_status)
    throw std::length_error(
        "MPI multisite RISM local grid exceeds the addressable vector range");
  std::vector<LocalGrid> grids;
  bool grids_allocated = true;
  try {
    grids.reserve(site_count);
    for (const auto& site : request.solvent.rism_sites) {
      const double bulk = std::max(site.bulk_density, 1e-12);
      grids.push_back(LocalGrid{n, tile.interior_z, tile.global_z_begin,
                                std::vector<double>(local_cells, bulk),
                                std::vector<double>(local_cells, bulk)});
    }
  } catch (const std::exception&) {
    grids_allocated = false;
  }
  int allocation_status = grids_allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &allocation_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!allocation_status)
    throw std::runtime_error(
        "MPI multisite RISM local grid allocation failed on a rank");
  const double h = std::max(request.grid_spacing, 1e-3);
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const double center = 0.5 * static_cast<double>(n-1) * h;
  double global_residual = 0.0;
  std::size_t iterations = 0;
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
    double local_residual = 0.0;
    if (has_rism_direct_correlation(request.solvent)) {
      std::vector<HaloExchange> halos(site_count);
      for (std::size_t site_index = 0; site_index < site_count; ++site_index)
        begin_halo_exchange(grids[site_index], rank, world, halos[site_index]);
      const auto neighbour = [n](std::size_t i, int delta) {
        if (n == 0) return std::size_t{0};
        if (delta == 0) return i % n;
        const std::size_t magnitude = delta < 0
            ? static_cast<std::size_t>(-(delta + 1)) + 1
            : static_cast<std::size_t>(delta);
        const std::size_t offset = magnitude % n;
        if (delta < 0)
          return offset <= i ? i - offset : n - (offset - i);
        return offset < n - i ? i + offset : offset - (n - i);
      };
      auto update_site_plane = [&](std::size_t site_index, std::size_t z_local) {
        auto& grid = grids[site_index];
        const auto& site = request.solvent.rism_sites[site_index];
        const double bulk = std::max(site.bulk_density, 1e-12);
        const std::size_t z_global = grid.z_begin + z_local - 1;
        for (std::size_t y = 0; y < n; ++y) for (std::size_t x = 0; x < n; ++x) {
          const Vec3 point{static_cast<double>(x) * h - center,
                           static_cast<double>(y) * h - center,
                           static_cast<double>(z_global) * h - center};
          const double site_potential = site.charge * external_potential(request, point);
          double correlation_term = 0.0;
          for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
            const double source_bulk = std::max(
                request.solvent.rism_sites[source_site].bulk_density, 1e-12);
            const auto& source_grid = grids[source_site];
            const std::size_t z_minus = z_local == 1 ? 0 : z_local - 1;
            const std::size_t z_plus = z_local == source_grid.local_z
                ? source_grid.local_z + 1 : z_local + 1;
            const double source_excess =
                (source_grid.density[source_grid.index(neighbour(x, -1), y, z_local)] +
                 source_grid.density[source_grid.index(neighbour(x, 1), y, z_local)] +
                 source_grid.density[source_grid.index(x, neighbour(y, -1), z_local)] +
                 source_grid.density[source_grid.index(x, neighbour(y, 1), z_local)] +
                 source_grid.density[source_grid.index(x, y, z_minus)] +
                 source_grid.density[source_grid.index(x, y, z_plus)] -
                 6.0 * source_bulk) / source_bulk;
            correlation_term += rism_direct_correlation_value(
                request.solvent, site_index, source_site, 0.0) * source_excess;
          }
          const double argument = -request.rism_reference_electrostatic_scale * site_potential * site_potential + correlation_term;
          const double bounded = std::clamp(argument, -50.0, 50.0);
          const double ratio = request.rism_closure == RismClosure::HNC
              ? std::exp(bounded)
              : (bounded < 0.0 ? std::exp(bounded) : 1.0 + bounded);
          const auto k = grid.index(x, y, z_local);
          const double target = bulk * std::max(ratio, 0.0);
          grid.next[k] = (1.0 - mixing) * grid.density[k] + mixing * target;
          local_residual = std::max(local_residual,
                                    std::abs(grid.next[k] - grid.density[k]));
        }
      };
      // Interior planes do not read the incoming z halos. Evaluate them while
      // all site halos are in flight, then finish communication before the two
      // boundary planes. This keeps the multi-site coupled CPU/MPI path from
      // paying the halo latency as a separate serialized phase each iteration.
      for (std::size_t site_index = 0; site_index < site_count; ++site_index) {
        const auto local_z = grids[site_index].local_z;
        if (local_z > 2)
          for (std::size_t z_local = 2; z_local < local_z; ++z_local)
            update_site_plane(site_index, z_local);
      }
      for (auto& halo : halos) finish_halo_exchange(halo);
      for (std::size_t site_index = 0; site_index < site_count; ++site_index) {
        const auto local_z = grids[site_index].local_z;
        update_site_plane(site_index, 1);
        if (local_z > 1) update_site_plane(site_index, local_z);
      }
      for (auto& grid : grids) grid.density.swap(grid.next);
    } else {
    for (std::size_t site_index = 0; site_index < site_count; ++site_index) {
      auto& grid = grids[site_index];
      const auto& site = request.solvent.rism_sites[site_index];
      const double bulk = std::max(site.bulk_density, 1e-12);
      const double correlation_length = std::max(site.correlation_length, h);
      const double correlation_weight = std::exp(-(h*h) / (2.0*correlation_length*correlation_length)) / 6.0;
      HaloExchange halo_exchange;
      begin_halo_exchange(grid, rank, world, halo_exchange);
      auto update_plane = [&](std::size_t z_local) {
        const std::size_t z_global = grid.z_begin + z_local - 1;
        for (std::size_t y = 0; y < n; ++y) for (std::size_t x = 0; x < n; ++x) {
          const Vec3 point{static_cast<double>(x)*h-center, static_cast<double>(y)*h-center, static_cast<double>(z_global)*h-center};
          const double site_potential = site.charge * external_potential(request, point);
          const auto neighbour = [&](std::size_t i, int delta) {
            if (n == 0) return std::size_t{0};
            if (delta == 0) return i % n;
            const std::size_t magnitude = delta < 0
                ? static_cast<std::size_t>(-(delta + 1)) + 1
                : static_cast<std::size_t>(delta);
            const std::size_t offset = magnitude % n;
            if (delta < 0)
              return offset <= i ? i - offset : n - (offset - i);
            return offset < n - i ? i + offset : offset - (n - i);
          };
          const std::size_t z_minus = z_local == 1 ? 0 : z_local-1;
          const std::size_t z_plus = z_local == grid.local_z ? grid.local_z+1 : z_local+1;
          const double neighbour_excess = (grid.density[grid.index(neighbour(x,-1), y, z_local)] + grid.density[grid.index(neighbour(x,1), y, z_local)] +
            grid.density[grid.index(x, neighbour(y,-1), z_local)] + grid.density[grid.index(x, neighbour(y,1), z_local)] +
            grid.density[grid.index(x, y, z_minus)] + grid.density[grid.index(x, y, z_plus)] - 6.0*bulk) / bulk;
          const double argument = -request.rism_reference_electrostatic_scale*site_potential*site_potential + correlation_weight*neighbour_excess;
          const double bounded = std::clamp(argument, -50.0, 50.0);
          const double ratio = request.rism_closure == RismClosure::HNC ? std::exp(bounded) : (bounded < 0.0 ? std::exp(bounded) : 1.0+bounded);
          const double target = bulk * std::max(ratio, 0.0);
          const auto k = grid.index(x, y, z_local);
          grid.next[k] = (1.0-mixing)*grid.density[k] + mixing*target;
          local_residual = std::max(local_residual, std::abs(grid.next[k]-grid.density[k]));
        }
      };
      if (grid.local_z > 2) for (std::size_t z_local = 2; z_local < grid.local_z; ++z_local) update_plane(z_local);
      finish_halo_exchange(halo_exchange);
      update_plane(1);
      if (grid.local_z > 1) update_plane(grid.local_z);
      grid.density.swap(grid.next);
    }
    }
    MPI_Allreduce(&local_residual, &global_residual, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    iterations = iter + 1;
    if (global_residual < request.convergence_threshold) break;
  }
  double local_energy = 0.0;
  for (std::size_t site_index = 0; site_index < site_count; ++site_index) {
    const double bulk = std::max(request.solvent.rism_sites[site_index].bulk_density, 1e-12);
    const auto& grid = grids[site_index];
    for (std::size_t z = 1; z <= grid.local_z; ++z) for (std::size_t y = 0; y < n; ++y) for (std::size_t x = 0; x < n; ++x) {
      local_energy += 0.5*(grid.density[grid.index(x,y,z)]-bulk)*h*h*h;
    }
  }
  double energy = 0.0; MPI_Allreduce(&local_energy, &energy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const bool output_plane_valid =
      plane == 0 || tile.interior_z <= vector_max / plane;
  const std::size_t local_output_cells =
      output_plane_valid ? plane * tile.interior_z : 0;
  const bool output_layout_valid =
      output_plane_valid && local_output_cells <= vector_max &&
      (site_count == 0 || local_output_cells <= vector_max / site_count);
  int output_layout_status = output_layout_valid ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &output_layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!output_layout_status)
    throw std::length_error(
        "MPI multisite RISM density export exceeds the addressable vector range");
  std::vector<double> local_density;
  bool output_allocated = true;
  try {
    local_density.resize(site_count * local_output_cells);
  } catch (const std::exception&) {
    output_allocated = false;
  }
  int output_status = output_allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &output_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!output_status)
    throw std::runtime_error(
        "MPI multisite RISM density export allocation failed on a rank");
  for (std::size_t site_index = 0; site_index < site_count; ++site_index) {
    const auto& grid = grids[site_index];
    const std::size_t offset = site_index*plane*tile.interior_z;
    for (std::size_t z = 0; z < tile.interior_z; ++z) for (std::size_t y = 0; y < n; ++y) for (std::size_t x = 0; x < n; ++x) {
      local_density[offset + (z*n+y)*n+x] = grid.density[grid.index(x,y,z+1)];
    }
  }
  SolvationResult result;
  result.energy = energy;
  result.solvent_density = std::move(local_density);
  result.iterations = iterations;
  result.residual = global_residual;
  result.converged = global_residual < request.convergence_threshold;
  result.global_grid_points = n; result.grid_z_begin = tile.global_z_begin; result.grid_z_extent = tile.interior_z;
  result.distributed = world > 1; result.density_site_count = site_count;
  return result;
}
}

SolvationResult solve_rism3d_mpi(const SolvationRequest& request) {
  int mpi_initialized = 0;
  MPI_Initialized(&mpi_initialized);
  if (!mpi_initialized) {
    throw std::runtime_error(
        "MPI backend requires MPI_Init before solve_rism3d_mpi()");
  }
  int mpi_finalized = 0;
  MPI_Finalized(&mpi_finalized);
  if (mpi_finalized) {
    throw std::runtime_error(
        "MPI backend cannot run after MPI_Finalize()");
  }
  // This entry point is collective regardless of the backend selector in its
  // request. Nested unified/direct solves already carry the common agreement.
  detail::agree_solvation_operation(request, 5);
  detail::SolvationOperationScope operation_scope(true);
  const int local_oz = request.rism_equation == RismEquation::OrnsteinZernike;
  int smallest_oz = 0;
  int largest_oz = 0;
  MPI_Allreduce(&local_oz, &smallest_oz, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local_oz, &largest_oz, 1, MPI_INT, MPI_MAX,
                MPI_COMM_WORLD);
  if (smallest_oz != largest_oz)
    throw std::invalid_argument(
        "MPI RISM ranks disagree on the selected equation");
  const bool reaction_preagreed = detail::reaction_queries_agreed;
  detail::ReactionQueryAgreementScope reaction_agreement_scope(true);
  if (!reaction_preagreed)
    detail::agree_reaction_queries(request, true);
  const bool oz_preagreed = detail::oz_request_agreed;
  detail::OzAgreementScope oz_agreement_scope(local_oz != 0);
  const bool reference_preagreed = reference_request_agreed;
  ReferenceAgreementScope reference_agreement_scope(local_oz == 0);
  if (local_oz && !oz_preagreed)
    detail::agree_oz_request_before_validation(request);
  if (!local_oz && !reference_preagreed) {
    agree_reference_runtime(request);
    agree_reference_control(request);
    agree_reference_validity(request);
  }
  validate_request(request);
  validate_parallel_backend(request.parallel);
  validate_rism_request(request);
  if (request.rism_equation == RismEquation::OrnsteinZernike)
    return solve_rism3d_oz(request);
  if (has_rism_convolution_kernel(request.solvent)) {
#if !defined(LIBSOLVENT_HAS_KOKKOS) || !defined(LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED)
    throw std::invalid_argument(
        "MPI rism_convolution_kernel requires the distributed Kokkos-FFT backend");
#else
    if (!use_kokkos(request.parallel) || !request.parallel.distributed_fft) {
      throw std::invalid_argument(
          "MPI rism_convolution_kernel requires initialized Kokkos and distributed_fft=true");
    }
#endif
  }
  if (has_rism_site_convolution_kernels(request.solvent)) {
#if !defined(LIBSOLVENT_HAS_KOKKOS) || !defined(LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED)
    throw std::invalid_argument(
        "MPI rism_site_convolution_kernels requires the distributed Kokkos-FFT backend");
#else
    if (!use_kokkos(request.parallel) || !request.parallel.distributed_fft) {
      throw std::invalid_argument(
          "MPI rism_site_convolution_kernels requires initialized Kokkos and distributed_fft=true");
    }
#endif
  }
  const auto finalize_result = [&](SolvationResult result) {
    if (request.derivatives != DerivativeLevel::Energy) {
      result.gradient = has_rism_direct_correlation(request.solvent) ||
                                has_rism_convolution_kernel(request.solvent) ||
                                has_rism_site_convolution_kernels(request.solvent)
          ? distributed_rism_finite_difference_gradient(request)
          : distributed_rism_gradient(request, result);
    }
    if (request.derivatives == DerivativeLevel::Hessian) {
      result.hessian = distributed_rism_hessian(request);
      result.hessian_source = HessianSource::CentralDifferenceReference;
    }
    return result;
  };
  if (request.solvent.rism_sites.size() > 1) {
    if (has_rism_direct_correlation(request.solvent)) {
#ifdef LIBSOLVENT_HAS_KOKKOS
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED
      if (use_kokkos(request.parallel) && request.parallel.distributed_fft) {
        return finalize_result(solve_rism3d_mpi_kokkos_fft(request));
      }
#endif
      if (use_kokkos(request.parallel)) {
        return finalize_result(solve_rism3d_mpi_kokkos_multisite(request));
      }
#endif
      return finalize_result(solve_rism3d_mpi_multisite(request));
    }
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (use_kokkos(request.parallel)) {
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED
      if (request.parallel.distributed_fft)
        return finalize_result(solve_rism3d_mpi_kokkos_fft(request));
#endif
      return finalize_result(solve_rism3d_mpi_kokkos_multisite(request));
    }
#endif
    return finalize_result(solve_rism3d_mpi_multisite(request));
  }
#ifdef LIBSOLVENT_HAS_KOKKOS
  if (use_kokkos(request.parallel)) {
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED
    if (request.parallel.distributed_fft)
      return finalize_result(solve_rism3d_mpi_kokkos_fft(request));
#endif
    return finalize_result(solve_rism3d_mpi_kokkos(request));
  }
#endif
  int rank = 0, world = 1; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &world);
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const double h = std::max(request.grid_spacing, 1e-3);
  const double bulk = std::max(request.rism_bulk_density, 1e-12);
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const double correlation_length = std::max(request.rism_correlation_length, h);
  const double correlation_weight = std::exp(-(h*h) / (2.0*correlation_length*correlation_length)) / 6.0;
  const auto tile = partition_z_slab(n, 1, rank, world);
  LocalGrid grid{n, tile.interior_z, tile.global_z_begin, std::vector<double>(n*n*(tile.interior_z+2), bulk), std::vector<double>(n*n*(tile.interior_z+2), bulk)};
  const double center = 0.5 * static_cast<double>(n-1) * h;
  double global_residual = 0.0; std::size_t iterations = 0;
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
    HaloExchange halo_exchange;
    begin_halo_exchange(grid, rank, world, halo_exchange);
    double local_residual = 0.0;
    auto update_plane = [&](std::size_t z_local) {
      const std::size_t z_global = grid.z_begin + z_local - 1;
      for (std::size_t y = 0; y < n; ++y) for (std::size_t x = 0; x < n; ++x) {
        const Vec3 point{static_cast<double>(x)*h-center, static_cast<double>(y)*h-center, static_cast<double>(z_global)*h-center};
        const double potential = external_potential(request, point);
        const auto neighbour = [&](std::size_t i, int delta) {
          if (n == 0) return std::size_t{0};
          if (delta == 0) return i % n;
          const std::size_t magnitude = delta < 0
              ? static_cast<std::size_t>(-(delta + 1)) + 1
              : static_cast<std::size_t>(delta);
          const std::size_t offset = magnitude % n;
          if (delta < 0)
            return offset <= i ? i - offset : n - (offset - i);
          return offset < n - i ? i + offset : offset - (n - i);
        };
        const std::size_t z_minus = z_local == 1 ? 0 : z_local-1;
        const std::size_t z_plus = z_local == grid.local_z ? grid.local_z+1 : z_local+1;
        const double neighbour_excess = (grid.density[grid.index(neighbour(x,-1), y, z_local)] + grid.density[grid.index(neighbour(x,1), y, z_local)] +
          grid.density[grid.index(x, neighbour(y,-1), z_local)] + grid.density[grid.index(x, neighbour(y,1), z_local)] +
          grid.density[grid.index(x, y, z_minus)] + grid.density[grid.index(x, y, z_plus)] - 6.0*bulk) / bulk;
        const double argument = -request.rism_reference_electrostatic_scale*potential*potential + correlation_weight*neighbour_excess;
        const double bounded = std::clamp(argument, -50.0, 50.0);
        const double ratio = request.rism_closure == RismClosure::HNC ? std::exp(bounded) : (bounded < 0.0 ? std::exp(bounded) : 1.0+bounded);
        const double target = bulk * std::max(ratio, 0.0);
        const auto k = grid.index(x, y, z_local);
        grid.next[k] = (1.0-mixing)*grid.density[k] + mixing*target;
        local_residual = std::max(local_residual, std::abs(grid.next[k]-grid.density[k]));
      }
    };
    if (grid.local_z > 2) for (std::size_t z_local = 2; z_local < grid.local_z; ++z_local) update_plane(z_local);
    finish_halo_exchange(halo_exchange);
    update_plane(1);
    if (grid.local_z > 1) update_plane(grid.local_z);
    grid.density.swap(grid.next);
    MPI_Allreduce(&local_residual, &global_residual, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    iterations = iter+1;
    if (global_residual < request.convergence_threshold) break;
  }
  double local_energy = 0.0;
  for (std::size_t z = 1; z <= grid.local_z; ++z) for (std::size_t y = 0; y < n; ++y) for (std::size_t x = 0; x < n; ++x) {
    local_energy += 0.5*(grid.density[grid.index(x,y,z)]-bulk)*h*h*h;
  }
  double energy = 0.0; MPI_Allreduce(&local_energy, &energy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  std::vector<double> local_density(n*n*grid.local_z);
  for (std::size_t z = 0; z < grid.local_z; ++z) for (std::size_t y = 0; y < n; ++y) for (std::size_t x = 0; x < n; ++x) {
    local_density[(z*n+y)*n+x] = grid.density[grid.index(x,y,z+1)];
  }
  SolvationResult result;
  result.energy = energy;
  result.solvent_density = std::move(local_density);
  result.iterations = iterations;
  result.residual = global_residual;
  result.converged = global_residual < request.convergence_threshold;
  result.global_grid_points = n; result.grid_z_begin = grid.z_begin; result.grid_z_extent = grid.local_z; result.distributed = world > 1;
  return finalize_result(std::move(result));
}
#else
SolvationResult solve_rism3d_mpi(const SolvationRequest&) {
  throw std::runtime_error("MPI backend was retired; distribute complete requests in the host");
}
#endif
} // namespace libsolvent
