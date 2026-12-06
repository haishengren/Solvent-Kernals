#include "libsolvent/parallel.hpp"
#include "libsolvent/rism.hpp"
#include "libsolvent/validation.hpp"
#include <array>
#include <cstring>
#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace libsolvent {
namespace {
RismGridDomain describe_grid(std::size_t n, double spacing, Vec3 center) {
  if (n < 4 || !std::isfinite(spacing) || spacing <= 0.0 ||
      !std::isfinite(center.x) || !std::isfinite(center.y) ||
      !std::isfinite(center.z))
    throw std::invalid_argument("RISM domain requires at least four points, "
                                "positive spacing and finite center");
  if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      n > std::numeric_limits<std::size_t>::max() / n / n)
    throw std::length_error(
        "RISM grid dimension exceeds the supported index range");
  const double half = 0.5 * static_cast<double>(n - 1) * spacing;
  RismGridDomain domain{n,
                        spacing,
                        center,
                        {center.x - half, center.y - half, center.z - half},
                        {center.x + half, center.y + half, center.z + half}};
  auto representable = [&](double first, double last) {
    return std::isfinite(first) && std::isfinite(last) && first < last &&
           spacing >= std::nextafter(first, last) - first &&
           spacing >= last - std::nextafter(last, first);
  };
  const double volume = std::pow(spacing, 3);
  if (!std::isfinite(half) || !std::isfinite(volume) || volume <= 0.0 ||
      !representable(domain.first_point.x, domain.last_point.x) ||
      !representable(domain.first_point.y, domain.last_point.y) ||
      !representable(domain.first_point.z, domain.last_point.z))
    throw std::invalid_argument("RISM domain coordinates, spacing or cell "
                                "volume are not representable");
  return domain;
}

std::size_t grid_limit(std::size_t sites) {
  const auto maximum = std::vector<double>().max_size();
  sites = std::max<std::size_t>(1, sites);
  // Bound flattened complex pair spectra as two scalar components per pair.
  if (sites > maximum / sites || sites * sites > maximum / 2)
    throw std::length_error("RISM site-pair count exceeds addressable storage");
  const auto limit = maximum / (2 * sites * sites);
  std::size_t first = 0,
              last = std::min(limit, static_cast<std::size_t>(
                                         std::numeric_limits<int>::max()));
  while (first < last) {
    const auto middle = first + (last - first + 1) / 2;
    if (middle <= limit / middle / middle)
      first = middle;
    else
      last = middle - 1;
  }
  return first;
}

std::size_t smooth_dimension(std::size_t minimum, std::size_t limit) {
  if (minimum > limit)
    throw std::length_error("RISM padded domain exceeds addressable storage");
  std::size_t best = 0;
  for (std::size_t two = 1; two <= limit;) {
    for (std::size_t three = two; three <= limit;) {
      auto value = three;
      while (value < minimum && value <= limit / 5)
        value *= 5;
      if (value >= minimum && (!best || value < best))
        best = value;
      if (three > limit / 3)
        break;
      three *= 3;
    }
    if (two > limit / 2)
      break;
    two *= 2;
  }
  if (!best)
    throw std::length_error(
        "no supported FFT dimension covers the RISM domain");
  return best;
}
} // namespace

RismGridDomain rism_grid_domain(const SolvationRequest &request) {
  validate_rism_grid_options(request);
  if (request.grid_points == 0)
    throw std::invalid_argument("RISM grid_points must be positive");
  return describe_grid(std::max<std::size_t>(4, request.grid_points),
                       request.grid_spacing, request.rism_grid_center);
}

RismGridDomain configure_rism_grid(SolvationRequest &request, double padding,
                                   std::size_t minimum_points) {
  if (request.model != ModelKind::RISM3D ||
      request.rism_equation != RismEquation::OrnsteinZernike)
    throw std::invalid_argument(
        "automatic RISM domain preparation requires the OZ model");
  if (!request.solvent.rism_bulk_susceptibility.empty() ||
      !request.solvent.rism_bulk_susceptibility_local.empty() ||
      request.solvent.rism_bulk_susceptibility_local_z_begin != 0 ||
      request.solvent.rism_bulk_susceptibility_local_z_extent != 0)
    throw std::invalid_argument("automatic RISM domain cannot resize a "
                                "real-space susceptibility; use radial input");
  if (!std::isfinite(padding) || padding <= 0.0 ||
      !std::isfinite(request.grid_spacing) || request.grid_spacing <= 0.0)
    throw std::invalid_argument(
        "RISM domain padding and spacing must be positive and finite");
  Vec3 lower{}, upper{};
  bool populated = false;
  auto add = [&](const Vec3 &position) {
    if (!std::isfinite(position.x) || !std::isfinite(position.y) ||
        !std::isfinite(position.z))
      throw std::invalid_argument(
          "automatic RISM domain requires finite source positions");
    if (!populated) {
      lower = upper = position;
      populated = true;
    } else {
      lower = {std::min(lower.x, position.x), std::min(lower.y, position.y),
               std::min(lower.z, position.z)};
      upper = {std::max(upper.x, position.x), std::max(upper.y, position.y),
               std::max(upper.z, position.z)};
    }
  };
  // Atom positions are always included: they remain LJ centers when fitted
  // ESP charges override the nuclear/atomic electrostatic representation.
  for (const auto &atom : request.molecule.atoms)
    add(atom.position);
  for_each_electrostatic_source(
      request, [&](const Vec3 &position, double charge) {
        if (!std::isfinite(charge))
          throw std::invalid_argument(
              "automatic RISM domain requires finite source charges");
        if (charge != 0.0)
          add(position);
      });
  if (!populated)
    throw std::invalid_argument(
        "automatic RISM domain has no atom or charged source to enclose");
  const Vec3 center{0.5 * lower.x + 0.5 * upper.x,
                    0.5 * lower.y + 0.5 * upper.y,
                    0.5 * lower.z + 0.5 * upper.z};
  const long double diameter =
      std::max({static_cast<long double>(upper.x) - lower.x,
                static_cast<long double>(upper.y) - lower.y,
                static_cast<long double>(upper.z) - lower.z});
  const long double needed =
      std::ceil((diameter + 2.0L * padding) / request.grid_spacing) + 1.0L;
  const auto limit = grid_limit(request.solvent.rism_sites.size());
  if (!std::isfinite(needed) || needed > static_cast<long double>(limit))
    throw std::length_error("RISM padded domain dimension is not addressable");
  auto n = smooth_dimension(std::max({std::size_t{4}, minimum_points,
                                      static_cast<std::size_t>(needed)}),
                            limit);
  auto covers = [&](const RismGridDomain &domain) {
    auto axis = [&](double first, double last, double lo, double hi) {
      return static_cast<long double>(first) <=
                 static_cast<long double>(lo) - padding &&
             static_cast<long double>(last) >=
                 static_cast<long double>(hi) + padding;
    };
    return axis(domain.first_point.x, domain.last_point.x, lower.x, upper.x) &&
           axis(domain.first_point.y, domain.last_point.y, lower.y, upper.y) &&
           axis(domain.first_point.z, domain.last_point.z, lower.z, upper.z);
  };
  auto domain = describe_grid(n, request.grid_spacing, center);
  // Outward coverage can require one more dimension after rounding a shifted
  // midpoint. Do not shrink padding to accommodate floating-point rounding.
  while (!covers(domain)) {
    if (n == limit)
      throw std::length_error(
          "RISM rounded domain cannot preserve the requested padding");
    n = smooth_dimension(n + 1, limit);
    domain = describe_grid(n, request.grid_spacing, center);
  }
  request.grid_points = n;
  request.rism_grid_center = center;
  return domain;
}
RismGridDomain configure_rism_grid_mpi(SolvationRequest &request,
                                       double padding,
                                       std::size_t minimum_points, int root) {
#ifdef LIBSOLVENT_HAS_MPI
  if (!mpi_runtime_initialized())
    throw std::runtime_error(
        "collective RISM grid preparation requires active MPI_Init");
  int rank = 0, world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  const bool valid = root >= 0 && root < world && std::isfinite(padding) &&
                     padding > 0.0 && std::isfinite(request.grid_spacing) &&
                     request.grid_spacing > 0.0 &&
                     request.model == ModelKind::RISM3D &&
                     request.rism_equation == RismEquation::OrnsteinZernike &&
                     request.solvent.rism_bulk_susceptibility.empty() &&
                     request.solvent.rism_bulk_susceptibility_local.empty() &&
                     request.solvent.rism_bulk_susceptibility_local_z_begin == 0 &&
                     request.solvent.rism_bulk_susceptibility_local_z_extent == 0;
  const unsigned long long controls[4] = {static_cast<unsigned long long>(root),
                                          minimum_points, valid ? 1ull : 0ull,
                                          request.solvent.rism_sites.size()};
  unsigned long long smallest[4]{}, largest[4]{};
  MPI_Allreduce(controls, smallest, 4, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(controls, largest, 4, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                MPI_COMM_WORLD);
  if (!smallest[2])
    throw std::invalid_argument(
        "invalid collective OZ grid controls on a rank");
  if (smallest[0] != largest[0] || smallest[1] != largest[1] ||
      smallest[3] != largest[3])
    throw std::invalid_argument(
        "MPI ranks disagree on RISM grid root or minimum dimension");
  const double values[2] = {padding, request.grid_spacing};
  double minima[2]{}, maxima[2]{};
  MPI_Allreduce(values, minima, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(values, maxima, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (minima[0] != maxima[0] || minima[1] != maxima[1])
    throw std::invalid_argument(
        "MPI ranks disagree on RISM grid padding or spacing");
  RismGridDomain domain;
  int prepared = 1;
  std::array<char, 4096> error{};
  if (rank == root) {
    const auto original_points = request.grid_points;
    const auto original_center = request.rism_grid_center;
    try {
      domain = configure_rism_grid(
          request, padding,
          std::max(minimum_points, static_cast<std::size_t>(world)));
      // Keep the request unchanged until all ranks accept its addressability.
      request.grid_points = original_points;
      request.rism_grid_center = original_center;
    } catch (const std::exception &exception) {
      prepared = 0;
      const char *message = exception.what();
      std::memcpy(error.data(), message,
                  std::min(std::strlen(message), error.size() - 1));
    }
  }
  MPI_Bcast(&prepared, 1, MPI_INT, root, MPI_COMM_WORLD);
  if (!prepared) {
    MPI_Bcast(error.data(), static_cast<int>(error.size()), MPI_CHAR, root,
              MPI_COMM_WORLD);
    throw std::runtime_error(error.data());
  }
  unsigned long long dimension = domain.points;
  double parameters[10] = {domain.spacing,       domain.center.x,
                           domain.center.y,      domain.center.z,
                           domain.first_point.x, domain.first_point.y,
                           domain.first_point.z, domain.last_point.x,
                           domain.last_point.y,  domain.last_point.z};
  MPI_Bcast(&dimension, 1, MPI_UNSIGNED_LONG_LONG, root, MPI_COMM_WORLD);
  MPI_Bcast(parameters, 10, MPI_DOUBLE, root, MPI_COMM_WORLD);
  domain = {static_cast<std::size_t>(dimension),
            parameters[0],
            {parameters[1], parameters[2], parameters[3]},
            {parameters[4], parameters[5], parameters[6]},
            {parameters[7], parameters[8], parameters[9]}};
  int locally_valid = 1;
  try {
    if (dimension > grid_limit(request.solvent.rism_sites.size()))
      locally_valid = 0;
    (void)describe_grid(domain.points, domain.spacing, domain.center);
  } catch (const std::exception &) {
    locally_valid = 0;
  }
  MPI_Allreduce(MPI_IN_PLACE, &locally_valid, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!locally_valid)
    throw std::length_error(
        "prepared RISM domain is not addressable or representable on a rank");
  request.grid_points = domain.points;
  request.rism_grid_center = domain.center;
  return domain;
#else
  (void)request;
  (void)padding;
  (void)minimum_points;
  (void)root;
  throw std::runtime_error(
      "collective RISM grid preparation is not supported; distribute complete requests in the host");
#endif
}
} // namespace libsolvent
