#pragma once

#ifdef LIBSOLVENT_HAS_KOKKOS

#include "libsolvent/geometry.hpp"
#include "libsolvent/partition.hpp"

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace libsolvent::detail {

// Fixed exposed atomic-sphere derivatives. Geometry and contraction weights
// remain in the caller's device views; this object only uploads ownership and
// the local atom-to-point map. A rank with no boundary rows still returns one
// (zero) gradient per atom, ready for the caller's common MPI reduction.
struct HardSphereDeviceGradientData {
  using Points = Kokkos::View<double*[8], Kokkos::LayoutLeft>;
  using Sources = Kokkos::View<double*[4], Kokkos::LayoutLeft>;
  using Coefficients = Kokkos::View<double*[5], Kokkos::LayoutLeft>;
  using Gradient = Kokkos::View<double*[3], Kokkos::LayoutLeft>;
  using Indices = Kokkos::View<std::size_t*>;
  using Policy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                                    Kokkos::IndexType<std::size_t>>;

  Indices owners, atom_point_offsets, atom_points;
  Gradient point_gradient, atom_gradient;

  HardSphereDeviceGradientData(const std::vector<SurfacePoint>& surface,
                              std::size_t atom_count, RangeTile tile)
      : point_count_(surface.size()), atom_count_(atom_count), tile_(tile) {
    if (tile.begin > point_count_ || tile.count > point_count_ - tile.begin)
      throw std::invalid_argument("hard-sphere device gradient tile is outside the surface");
    if (atom_count == std::numeric_limits<std::size_t>::max())
      throw std::length_error("hard-sphere device gradient CSR offset count overflows");
    check_allocation(point_count_, 1, sizeof(std::size_t));
    check_allocation(atom_count + 1, 1, sizeof(std::size_t));
    check_allocation(tile.count, 1, sizeof(std::size_t));
    check_allocation(tile.count, 3, sizeof(double));
    check_allocation(atom_count, 3, sizeof(double));
    if (atom_count > std::vector<Vec3>().max_size() ||
        atom_count + 1 > std::vector<std::size_t>().max_size())
      throw std::length_error("hard-sphere device gradient exceeds the host container size range");

    // Construct a stable CSR in point order. All indices in atom_points are
    // local to this rank, while owners covers the global operator geometry.
    std::vector<std::size_t> offsets(atom_count + 1, 0);
    for (std::size_t i = 0; i < point_count_; ++i) {
      const auto& point = surface[i];
      if (point.atom_index >= atom_count ||
          !std::isfinite(point.area) || point.area <= 0.0)
        throw std::invalid_argument(
            "hard-sphere device gradient requires positive tessera areas and valid owners");
      if (i >= tile.begin && i - tile.begin < tile.count)
        ++offsets[point.atom_index + 1];
    }
    for (std::size_t atom = 0; atom < atom_count; ++atom)
      offsets[atom + 1] += offsets[atom];
    if (offsets.back() != tile.count)
      throw std::logic_error("hard-sphere device gradient CSR does not cover its tile");

    owners = Indices("pcm_device_gradient_owners", point_count_);
    atom_point_offsets = Indices("pcm_device_gradient_atom_offsets", atom_count + 1);
    atom_points = Indices("pcm_device_gradient_atom_points", tile.count);
    point_gradient = Gradient("pcm_device_gradient_points", tile.count);
    atom_gradient = Gradient("pcm_device_gradient_atoms", atom_count);
    auto host_owners = Kokkos::create_mirror_view(owners);
    auto host_offsets = Kokkos::create_mirror_view(atom_point_offsets);
    auto host_indices = Kokkos::create_mirror_view(atom_points);
    for (std::size_t i = 0; i < point_count_; ++i)
      host_owners(i) = surface[i].atom_index;
    for (std::size_t atom = 0; atom <= atom_count; ++atom)
      host_offsets(atom) = offsets[atom];
    auto cursors = offsets;
    for (std::size_t local = 0; local < tile.count; ++local) {
      const std::size_t owner = surface[tile.begin + local].atom_index;
      host_indices(cursors[owner]++) = local;
    }
    Kokkos::deep_copy(owners, host_owners);
    Kokkos::deep_copy(atom_point_offsets, host_offsets);
    Kokkos::deep_copy(atom_points, host_indices);
    Kokkos::fence("hard-sphere device gradient ownership upload complete");
  }

  // Columns: potential_response, single_layer_left, charges,
  // double_layer_left, double_layer_right. Source rows are a moving nuclear
  // prefix followed by fixed quadrature sources, or entirely fixed ESP input.
  // Areas, normals and intrinsic radii remain fixed during this contraction.
  std::vector<Vec3> contract(Points points, Sources sources,
                             Coefficients coefficients, std::size_t begin,
                             std::size_t moving_source_count,
                             bool with_double_layer) const {
    if (points.extent(0) != point_count_ || coefficients.extent(0) != point_count_ ||
        points.extent(1) != 8 || sources.extent(1) != 4 || coefficients.extent(1) != 5)
      throw std::invalid_argument("hard-sphere device gradient views do not match the surface");
    if (begin != tile_.begin)
      throw std::invalid_argument("hard-sphere device gradient begin differs from its ownership tile");
    if (moving_source_count > atom_count_ || moving_source_count > sources.extent(0))
      throw std::invalid_argument("hard-sphere device gradient source layout lacks its nuclear prefix");

    const auto own = owners;
    const auto pg = point_gradient;
    const auto ag = atom_gradient;
    const auto offsets = atom_point_offsets;
    const auto indices = atom_points;
    const std::size_t n = point_count_, count = tile_.count, atoms = atom_count_;
    Kokkos::parallel_for("libsolvent::pcm_device_owned_point_gradient", Policy(0, count),
      KOKKOS_LAMBDA(const std::size_t local) {
        const std::size_t i = begin + local;
        double gx = 0.0, gy = 0.0, gz = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
          if (own(i) == own(j)) continue;
          const double dx = points(i, 0) - points(j, 0);
          const double dy = points(i, 1) - points(j, 1);
          const double dz = points(i, 2) - points(j, 2);
          const double actual_r = Kokkos::sqrt(dx*dx + dy*dy + dz*dz);
          const double r = Kokkos::fmax(actual_r, 1.0e-8);
          const double inverse_cube = 1.0 / (r*r*r);
          if (actual_r > 1.0e-8) {
            const double single = (coefficients(i, 1) * coefficients(j, 2) +
                                   coefficients(j, 1) * coefficients(i, 2)) * inverse_cube;
            gx += single * dx; gy += single * dy; gz += single * dz;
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
        for (std::size_t source = 0; source < sources.extent(0); ++source) {
          if (source < moving_source_count && own(i) == source) continue;
          const double dx = points(i, 0) - sources(source, 0);
          const double dy = points(i, 1) - sources(source, 1);
          const double dz = points(i, 2) - sources(source, 2);
          const double r = Kokkos::sqrt(dx*dx + dy*dy + dz*dz);
          if (r <= 1.0e-8) continue; // derivative of the distance floor is zero
          const double value = -coefficients(i, 0) * sources(source, 3) / (r*r*r);
          gx += value * dx; gy += value * dy; gz += value * dz;
        }
        pg(local, 0) = gx; pg(local, 1) = gy; pg(local, 2) = gz;
      });
    Kokkos::parallel_for("libsolvent::pcm_device_atom_gradient_no_atomics", Policy(0, atoms),
      KOKKOS_LAMBDA(const std::size_t atom) {
        double gx = 0.0, gy = 0.0, gz = 0.0;
        for (std::size_t term = offsets(atom); term < offsets(atom + 1); ++term) {
          const std::size_t local = indices(term);
          gx += pg(local, 0); gy += pg(local, 1); gz += pg(local, 2);
        }
        if (atom < moving_source_count) {
          for (std::size_t local = 0; local < count; ++local) {
            const std::size_t i = begin + local;
            if (own(i) == atom) continue;
            const double dx = points(i, 0) - sources(atom, 0);
            const double dy = points(i, 1) - sources(atom, 1);
            const double dz = points(i, 2) - sources(atom, 2);
            const double r = Kokkos::sqrt(dx*dx + dy*dy + dz*dz);
            if (r <= 1.0e-8) continue;
            const double value = coefficients(i, 0) * sources(atom, 3) / (r*r*r);
            gx += value * dx; gy += value * dy; gz += value * dz;
          }
        }
        ag(atom, 0) = gx; ag(atom, 1) = gy; ag(atom, 2) = gz;
      });

    // This is the only device-to-host export: three values per atom.
    auto host_gradient = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, ag);
    Kokkos::fence("hard-sphere device gradient contraction complete");
    std::vector<Vec3> result(atoms);
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      const double x = host_gradient(atom, 0), y = host_gradient(atom, 1), z = host_gradient(atom, 2);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
        throw std::overflow_error("hard-sphere device gradient contraction overflow");
      result[atom] = {x, y, z};
    }
    return result;
  }

private:
  static void check_allocation(std::size_t count, std::size_t columns,
                               std::size_t element_bytes) {
    const auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (columns == 0 || element_bytes == 0 ||
        count > limit / columns / element_bytes)
      throw std::length_error("hard-sphere device gradient allocation exceeds the addressable range");
  }

  std::size_t point_count_, atom_count_;
  RangeTile tile_;
};

} // namespace libsolvent::detail

#endif // LIBSOLVENT_HAS_KOKKOS
