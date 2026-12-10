#include "continuum_boundary.hpp"
#include "libsolvent/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace libsolvent::detail {
namespace {
constexpr double pi = 3.1415926535897932384626433832795;
}

ContinuumBoundaryOperators assemble_continuum_boundary(
    const SolvationRequest& request, const std::vector<SurfacePoint>& surface,
    bool with_double_layer) {
  const std::size_t n = surface.size();
  if (n != 0 && n > std::vector<double>().max_size() / n)
    throw std::length_error("continuum boundary matrix exceeds the addressable size range");
  std::vector<double> radius(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& point = surface[i];
    if (point.atom_index >= request.molecule.atoms.size() ||
        !std::isfinite(point.area) || point.area <= 0.0)
      throw std::invalid_argument("continuum boundary requires positive tessera areas and valid owners");
    radius[i] = norm(point.position - request.molecule.atoms[point.atom_index].position);
    if (!std::isfinite(radius[i]) || radius[i] <= 0.0)
      throw std::invalid_argument("continuum boundary requires positive cavity radii");
  }
  ContinuumBoundaryOperators operators;
  operators.single_layer.resize(n * n);
  if (with_double_layer) operators.double_layer_area.resize(n * n);
  operators.potential.resize(n);

#ifdef LIBSOLVENT_HAS_KOKKOS
  if (use_kokkos(request.parallel)) {
    using Exec = Kokkos::DefaultExecutionSpace;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    // x,y,z,nx,ny,nz,area,radius: capture only device-accessible views.
    Kokkos::View<double*[8], Kokkos::LayoutRight> points("pcm_boundary_points", n);
    auto host_points = Kokkos::create_mirror_view(points);
    for (std::size_t i = 0; i < n; ++i) {
      host_points(i, 0) = surface[i].position.x;
      host_points(i, 1) = surface[i].position.y;
      host_points(i, 2) = surface[i].position.z;
      host_points(i, 3) = surface[i].normal.x;
      host_points(i, 4) = surface[i].normal.y;
      host_points(i, 5) = surface[i].normal.z;
      host_points(i, 6) = surface[i].area;
      host_points(i, 7) = radius[i];
    }
    Kokkos::View<double*[4], Kokkos::LayoutRight> sources(
        "pcm_boundary_sources", electrostatic_source_count(request));
    auto host_sources = Kokkos::create_mirror_view(sources);
    std::size_t source_index = 0;
    for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
      host_sources(source_index, 0) = position.x;
      host_sources(source_index, 1) = position.y;
      host_sources(source_index, 2) = position.z;
      host_sources(source_index, 3) = charge;
      ++source_index;
    });
    Kokkos::deep_copy(points, host_points);
    Kokkos::deep_copy(sources, host_sources);
    Kokkos::View<double*> single("pcm_single_layer", n * n);
    Kokkos::View<double*> double_area("pcm_double_layer_area", with_double_layer ? n * n : 0);
    Kokkos::View<double*> potential("pcm_boundary_potential", n);
    Kokkos::parallel_for("libsolvent::pcm_boundary_operators", Policy(0, n * n),
      KOKKOS_LAMBDA(const std::size_t index) {
        const std::size_t i = index / n, j = index % n;
        if (i == j) {
          // Uniform disk self integral divided by its area. For a spherical
          // patch the principal-value D self term is -Sii/(2*radius).
          const double self = 2.0 * Kokkos::sqrt(pi / points(i, 6));
          single(index) = self;
          if (with_double_layer)
            double_area(index) = -0.5 * self * points(i, 6) / points(i, 7);
        } else {
          const double dx = points(i, 0) - points(j, 0);
          const double dy = points(i, 1) - points(j, 1);
          const double dz = points(i, 2) - points(j, 2);
          const double r = Kokkos::fmax(Kokkos::sqrt(dx*dx + dy*dy + dz*dz), 1.0e-8);
          single(index) = 1.0 / r;
          if (with_double_layer)
            double_area(index) = (dx * points(j, 3) + dy * points(j, 4) +
                                  dz * points(j, 5)) * points(j, 6) / (r*r*r);
        }
      });
    Kokkos::parallel_for("libsolvent::pcm_boundary_potential", Policy(0, n),
      KOKKOS_LAMBDA(const std::size_t i) {
        double value = 0.0;
        for (std::size_t a = 0; a < sources.extent(0); ++a) {
          const double dx = points(i, 0) - sources(a, 0);
          const double dy = points(i, 1) - sources(a, 1);
          const double dz = points(i, 2) - sources(a, 2);
          const double r = Kokkos::fmax(Kokkos::sqrt(dx*dx + dy*dy + dz*dz), 1.0e-8);
          value += sources(a, 3) / r;
        }
        potential(i) = value;
      });
    auto host_single = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, single);
    auto host_double = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, double_area);
    auto host_potential = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, potential);
    for (std::size_t i = 0; i < n * n; ++i) {
      operators.single_layer[i] = host_single(i);
      if (with_double_layer) operators.double_layer_area[i] = host_double(i);
    }
    for (std::size_t i = 0; i < n; ++i) operators.potential[i] = host_potential(i);
    return operators;
  }
#endif

  for (std::size_t i = 0; i < n; ++i) {
    for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
      operators.potential[i] += charge / std::max(norm(surface[i].position - position), 1.0e-8);
    });
    for (std::size_t j = 0; j < n; ++j) {
      const std::size_t index = i * n + j;
      if (i == j) {
        const double self = 2.0 * std::sqrt(pi / surface[i].area);
        operators.single_layer[index] = self;
        if (with_double_layer)
          operators.double_layer_area[index] = -0.5 * self * surface[i].area / radius[i];
      } else {
        const Vec3 displacement = surface[i].position - surface[j].position;
        const double r = std::max(norm(displacement), 1.0e-8);
        operators.single_layer[index] = 1.0 / r;
        if (with_double_layer)
          operators.double_layer_area[index] = dot(displacement, surface[j].normal) *
                                               surface[j].area / (r*r*r);
      }
    }
  }
  return operators;
}

std::vector<Vec3> contract_continuum_boundary_gradient(
    const SolvationRequest& request, const std::vector<SurfacePoint>& surface,
    const ContinuumBoundaryGradientWeights& weights, std::size_t begin,
    std::size_t end) {
  const std::size_t n = surface.size();
  const bool with_double_layer = !weights.double_layer_left.empty();
  if (weights.potential_response.size() != n || weights.single_layer_left.size() != n ||
      weights.charges.size() != n ||
      (with_double_layer && weights.double_layer_left.size() != n) ||
      weights.double_layer_right.size() != weights.double_layer_left.size())
    throw std::invalid_argument("continuum gradient weights do not match the surface size");
  // A fixed atomic-sphere cavity can differentiate the nuclear sources that
  // are generated alongside an electron-density quadrature.  Density-driven
  // cavities have additional area/position response terms that are not part
  // of this contraction and therefore remain on the finite-difference path
  // in the public model dispatch.
  if (!request.electron_density.empty() &&
      (request.use_density_cavity || request.use_density_isosurface))
    throw std::invalid_argument(
        "continuum boundary gradient requires a fixed density-independent cavity");
  const std::size_t atom_count = request.molecule.atoms.size();
  for (const auto& point : surface) {
    if (point.atom_index >= atom_count || !std::isfinite(point.area) || point.area <= 0.0)
      throw std::invalid_argument(
          "continuum gradient requires positive tessera areas and valid owners");
  }
  std::vector<Vec3> gradient(atom_count);
  begin = std::min(begin, n); end = std::min(end, n);
  if (end < begin) throw std::invalid_argument("continuum gradient range is reversed");
  const std::size_t count = end - begin;
  if (count == 0) return gradient;
  // `for_each_electrostatic_source` emits nuclear sources first when an
  // electron-density quadrature is present.  Only that prefix moves with the
  // molecule; quadrature points are fixed inputs.  Explicit ESP sources are
  // independent of atom coordinates.
  const std::size_t moving_source_count = request.electrostatic_sources.empty()
      ? request.molecule.atoms.size() : 0;
  std::vector<ChargeSource> sources;
  sources.reserve(electrostatic_source_count(request));
  for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
    sources.push_back({position, charge});
  });
  if (moving_source_count > sources.size())
    throw std::invalid_argument(
        "continuum gradient source layout does not contain all nuclear sources");

#ifdef LIBSOLVENT_HAS_KOKKOS
  if (use_kokkos(request.parallel)) {
    using Exec = Kokkos::DefaultExecutionSpace;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    Kokkos::View<double*[7], Kokkos::LayoutRight> points("pcm_derivative_points", n);
    Kokkos::View<std::size_t*> owners("pcm_derivative_owners", n);
    Kokkos::View<double*[5], Kokkos::LayoutRight> coefficients("pcm_derivative_weights", n);
    Kokkos::View<double*[4], Kokkos::LayoutRight> device_sources("pcm_derivative_sources", sources.size());
    auto host_points = Kokkos::create_mirror_view(points);
    auto host_owners = Kokkos::create_mirror_view(owners);
    auto host_coefficients = Kokkos::create_mirror_view(coefficients);
    auto host_sources = Kokkos::create_mirror_view(device_sources);
    for (std::size_t i = 0; i < n; ++i) {
      host_points(i, 0) = surface[i].position.x;
      host_points(i, 1) = surface[i].position.y;
      host_points(i, 2) = surface[i].position.z;
      host_points(i, 3) = surface[i].normal.x;
      host_points(i, 4) = surface[i].normal.y;
      host_points(i, 5) = surface[i].normal.z;
      host_points(i, 6) = surface[i].area;
      host_owners(i) = surface[i].atom_index;
      host_coefficients(i, 0) = weights.potential_response[i];
      host_coefficients(i, 1) = weights.single_layer_left[i];
      host_coefficients(i, 2) = weights.charges[i];
      host_coefficients(i, 3) = with_double_layer ? weights.double_layer_left[i] : 0.0;
      host_coefficients(i, 4) = with_double_layer ? weights.double_layer_right[i] : 0.0;
    }
    for (std::size_t a = 0; a < sources.size(); ++a) {
      host_sources(a, 0) = sources[a].position.x;
      host_sources(a, 1) = sources[a].position.y;
      host_sources(a, 2) = sources[a].position.z;
      host_sources(a, 3) = sources[a].charge;
    }
    Kokkos::deep_copy(points, host_points);
    Kokkos::deep_copy(owners, host_owners);
    Kokkos::deep_copy(coefficients, host_coefficients);
    Kokkos::deep_copy(device_sources, host_sources);
    Kokkos::View<double*[3], Kokkos::LayoutRight> point_gradient("pcm_derivative_point_gradient", count);
    Kokkos::View<double*[3], Kokkos::LayoutRight> atom_gradient("pcm_derivative_atom_gradient", atom_count);
    // Each point includes its row and column contributions. Atom ownership is
    // reduced separately, avoiding contested floating-point atomics.
    Kokkos::parallel_for("libsolvent::pcm_boundary_gradient", Policy(0, count),
      KOKKOS_LAMBDA(const std::size_t local) {
        const std::size_t i = begin + local;
        double gx = 0.0, gy = 0.0, gz = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
          if (owners(i) == owners(j)) continue;
          const double dx = points(i, 0) - points(j, 0);
          const double dy = points(i, 1) - points(j, 1);
          const double dz = points(i, 2) - points(j, 2);
          const double actual_r = Kokkos::sqrt(dx*dx + dy*dy + dz*dz);
          const double r = Kokkos::fmax(actual_r, 1.0e-8);
          const double inverse_cube = 1.0 / (r*r*r);
          if (actual_r > 1.0e-8) {
            const double s = (coefficients(i, 1) * coefficients(j, 2) +
                              coefficients(j, 1) * coefficients(i, 2)) * inverse_cube;
            gx += s * dx; gy += s * dy; gz += s * dz;
          }
          if (with_double_layer) {
            const double outgoing = coefficients(i, 3) * coefficients(j, 4) * points(j, 6);
            const double incoming = coefficients(j, 3) * coefficients(i, 4) * points(i, 6);
            const double nx = outgoing * points(j, 3) - incoming * points(i, 3);
            const double ny = outgoing * points(j, 4) - incoming * points(i, 4);
            const double nz = outgoing * points(j, 5) - incoming * points(i, 5);
            const double radial = actual_r > 1.0e-8
                ? 3.0 * (dx*nx + dy*ny + dz*nz) * inverse_cube / (r*r) : 0.0;
            gx += nx * inverse_cube - radial * dx;
            gy += ny * inverse_cube - radial * dy;
            gz += nz * inverse_cube - radial * dz;
          }
        }
        for (std::size_t a = 0; a < device_sources.extent(0); ++a) {
          if (a < moving_source_count && owners(i) == a) continue;
          const double dx = points(i, 0) - device_sources(a, 0);
          const double dy = points(i, 1) - device_sources(a, 1);
          const double dz = points(i, 2) - device_sources(a, 2);
          const double r = Kokkos::sqrt(dx*dx + dy*dy + dz*dz);
          if (r <= 1.0e-8) continue; // derivative of the distance floor is zero
          const double value = -coefficients(i, 0) * device_sources(a, 3) / (r*r*r);
          gx += value * dx; gy += value * dy; gz += value * dz;
        }
        point_gradient(local, 0) = gx; point_gradient(local, 1) = gy; point_gradient(local, 2) = gz;
      });
    Kokkos::parallel_for("libsolvent::pcm_boundary_gradient_atoms", Policy(0, atom_count),
      KOKKOS_LAMBDA(const std::size_t a) {
        double gx = 0.0, gy = 0.0, gz = 0.0;
        for (std::size_t local = 0; local < count; ++local) {
          const std::size_t i = begin + local;
          if (owners(i) == a) {
            gx += point_gradient(local, 0); gy += point_gradient(local, 1); gz += point_gradient(local, 2);
          } else if (a < moving_source_count) {
            const double dx = points(i, 0) - device_sources(a, 0);
            const double dy = points(i, 1) - device_sources(a, 1);
            const double dz = points(i, 2) - device_sources(a, 2);
            const double r = Kokkos::sqrt(dx*dx + dy*dy + dz*dz);
            if (r <= 1.0e-8) continue;
            const double value = coefficients(i, 0) * device_sources(a, 3) / (r*r*r);
            gx += value * dx; gy += value * dy; gz += value * dz;
          }
        }
        atom_gradient(a, 0) = gx; atom_gradient(a, 1) = gy; atom_gradient(a, 2) = gz;
      });
    auto host_gradient = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, atom_gradient);
    for (std::size_t a = 0; a < atom_count; ++a)
      gradient[a] = {host_gradient(a, 0), host_gradient(a, 1), host_gradient(a, 2)};
    return gradient;
  }
#endif

  for (std::size_t i = begin; i < end; ++i) {
    Vec3 point_gradient{};
    for (std::size_t j = 0; j < n; ++j) {
      if (surface[i].atom_index == surface[j].atom_index) continue;
      const Vec3 displacement = surface[i].position - surface[j].position;
      const double actual_r = norm(displacement);
      const double r = std::max(actual_r, 1.0e-8);
      const double inverse_cube = 1.0 / (r*r*r);
      if (actual_r > 1.0e-8) {
        const double s = (weights.single_layer_left[i] * weights.charges[j] +
                          weights.single_layer_left[j] * weights.charges[i]) * inverse_cube;
        point_gradient += displacement * s;
      }
      if (with_double_layer) {
        const double outgoing = weights.double_layer_left[i] * weights.double_layer_right[j] * surface[j].area;
        const double incoming = weights.double_layer_left[j] * weights.double_layer_right[i] * surface[i].area;
        const Vec3 normal_weight = surface[j].normal * outgoing - surface[i].normal * incoming;
        const double radial = actual_r > 1.0e-8
            ? 3.0 * dot(displacement, normal_weight) * inverse_cube / (r*r) : 0.0;
        point_gradient += normal_weight * inverse_cube - displacement * radial;
      }
    }
    for (std::size_t a = 0; a < sources.size(); ++a) {
      if (a < moving_source_count && surface[i].atom_index == a) continue;
      const Vec3 displacement = surface[i].position - sources[a].position;
      const double r = norm(displacement);
      if (r <= 1.0e-8) continue;
      const Vec3 value = displacement * (weights.potential_response[i] * sources[a].charge / (r*r*r));
      point_gradient -= value;
      if (a < moving_source_count) gradient[a] += value;
    }
    gradient[surface[i].atom_index] += point_gradient;
  }
  return gradient;
}

} // namespace libsolvent::detail
