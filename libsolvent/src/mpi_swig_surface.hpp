#pragma once

#include "continuum_krylov.hpp"
#include "libsolvent/swig.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent::detail {
namespace mpi_swig_surface_detail {

inline bool finite(const Vec3& value) {
  return std::isfinite(value.x) && std::isfinite(value.y) &&
         std::isfinite(value.z);
}

inline bool valid_point(const SwigSurfacePoint& point, std::size_t atoms) {
  return point.atom_index < atoms && finite(point.position) &&
         finite(point.normal) &&
         (point.normal.x != 0.0 || point.normal.y != 0.0 || point.normal.z != 0.0) &&
         std::isfinite(point.radius) &&
         point.radius > 0.0 && std::isfinite(point.base_area) &&
         point.base_area > 0.0 && std::isfinite(point.exposure) &&
         point.exposure >= 0.0 && point.exposure <= 1.0 &&
         std::isfinite(point.gaussian_exponent) &&
         point.gaussian_exponent > 0.0;
}

inline SwigSurface local_surface(const SolvationRequest& request,
                                bool with_gradient) {
  auto surface = swig_cavity_surface(request);
  if (!with_gradient)
    std::vector<SwigExposureDerivative>().swap(surface.exposure_derivatives);
  return surface;
}

} // namespace mpi_swig_surface_detail

// Every rank keeps all fixed SWIG points, including F=0, for a global
// matrix-free boundary operator. Exposure derivatives belong only to the
// rank's exact BoundaryDistribution point rows. Contracting
// those derivatives produces a partial full-atom gradient to be reduced by
// the caller. All communication is typed; no SwigSurface ABI is transmitted.
inline SwigSurface build_shared_swig_surface(
    const BoundaryDistribution& distribution, const SolvationRequest& request,
    bool with_gradient) {
  if (!distribution.distributed()) {
    auto surface = mpi_swig_surface_detail::local_surface(request, with_gradient);
    if (surface.points.size() != distribution.global_size())
      throw std::invalid_argument("SWIG geometry and boundary dimensions disagree");
    return surface;
  }
#ifdef LIBSOLVENT_HAS_MPI
  if (!mpi_runtime_initialized())
    throw std::runtime_error("shared SWIG construction requires active MPI_Init");
  const int rank = distribution.rank(), world = distribution.world();
  if (world == 1) {
    auto surface = mpi_swig_surface_detail::local_surface(request, with_gradient);
    if (surface.points.size() != distribution.global_size())
      throw std::invalid_argument("SWIG geometry and boundary dimensions disagree");
    return surface;
  }

  static_assert(sizeof(std::size_t) <= sizeof(unsigned long long));
  constexpr std::size_t block_size = 8192;
  constexpr std::size_t point_fields = 10;
  constexpr std::size_t derivative_fields = 3;
  static_assert(block_size <=
                static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                    point_fields);
  static_assert(block_size <=
                static_cast<std::size_t>(std::numeric_limits<int>::max()) / 2);

  // A disagreement would otherwise branch into different derivative streams.
  std::array<int, 2> modes{with_gradient ? 1 : 0, with_gradient ? 0 : 1};
  MPI_Allreduce(MPI_IN_PLACE, modes.data(), 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (modes[0] && modes[1])
    throw std::invalid_argument("MPI SWIG gradient modes differ between ranks");

  // Callbacks in this guard contain only local work. In particular, a failed
  // allocation/pack/unpack cannot skip a broadcast that another rank enters.
  // These are host arrays, so no device fence is needed in this adapter.
  auto local_phase = [&](const char* message, auto&& function) {
    distribution.phase(message, std::forward<decltype(function)>(function));
  };

  SwigSurface surface;
  std::array<char, 4097> error{};
  int root_success = 1;
  if (rank == 0) {
    try {
      // Bound the global point count before allocating the root geometry.
      const auto per_atom = request.swig.lebedev_points;
      if (per_atom != 0 && request.molecule.atoms.size() >
              static_cast<std::size_t>(std::numeric_limits<int>::max()) / per_atom)
        throw std::length_error("SWIG point count exceeds the MPI index range");
      surface = mpi_swig_surface_detail::local_surface(request, with_gradient);
      if (surface.atom_count != request.molecule.atoms.size() ||
          surface.points.size() != distribution.global_size() ||
          surface.points.size() >
              static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("SWIG geometry metadata has an invalid size");
      for (const auto& point : surface.points)
        if (!mpi_swig_surface_detail::valid_point(point, surface.atom_count))
          throw std::invalid_argument("SWIG geometry contains an invalid point");
      for (const auto& term : surface.exposure_derivatives) {
        if (term.point_index >= surface.points.size() ||
            term.other_atom >= surface.atom_count ||
            term.other_atom == surface.points[term.point_index].atom_index ||
            !mpi_swig_surface_detail::finite(term.derivative))
          throw std::invalid_argument("SWIG geometry contains an invalid derivative");
      }
    } catch (const std::exception& exception) {
      root_success = 0;
      std::strncpy(error.data(), exception.what(), error.size() - 1);
    } catch (...) {
      root_success = 0;
      std::strcpy(error.data(), "unknown SWIG geometry construction error");
    }
  }
  MPI_Bcast(&root_success, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (!root_success) {
    MPI_Bcast(error.data(), static_cast<int>(error.size()), MPI_CHAR, 0,
              MPI_COMM_WORLD);
    throw std::runtime_error(std::string("MPI root SWIG construction failed: ") +
                             error.data());
  }

  std::array<unsigned long long, 4> sizes{};
  if (rank == 0)
    sizes = {static_cast<unsigned long long>(surface.points.size()),
             static_cast<unsigned long long>(surface.atom_count),
             static_cast<unsigned long long>(surface.exposure_derivatives.size()),
             static_cast<unsigned long long>(request.swig.lebedev_points)};
  MPI_Bcast(sizes.data(), 4, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);

  std::size_t total = 0, atoms = 0, derivative_count = 0;
  RangeTile tile;
  std::vector<double> fields;
  std::vector<unsigned long long> indices;
  std::vector<SwigExposureDerivative> root_derivatives;
  local_phase("MPI shared SWIG metadata or allocation failed on a rank", [&] {
    const auto size_limit = std::numeric_limits<std::size_t>::max();
    if (sizes[0] > size_limit || sizes[1] > size_limit || sizes[2] > size_limit ||
        sizes[0] > static_cast<unsigned long long>(std::numeric_limits<int>::max()) ||
        sizes[0] > surface.points.max_size() ||
        sizes[1] > std::vector<Vec3>().max_size() ||
        sizes[1] != request.molecule.atoms.size() ||
        sizes[0] != distribution.global_size() ||
        sizes[3] != request.swig.lebedev_points ||
        (!with_gradient && sizes[2] != 0))
      throw std::length_error("SWIG metadata exceeds a rank's supported range");
    total = static_cast<std::size_t>(sizes[0]);
    atoms = static_cast<std::size_t>(sizes[1]);
    derivative_count = static_cast<std::size_t>(sizes[2]);
    if (request.swig.lebedev_points == 0 ||
        atoms > surface.points.max_size() / request.swig.lebedev_points ||
        atoms * request.swig.lebedev_points != total)
      throw std::invalid_argument("SWIG point and atom counts disagree");
    tile = distribution.tile();
    surface.atom_count = atoms;
    if (rank != 0) surface.points.resize(total);
    else root_derivatives.swap(surface.exposure_derivatives);
    const std::size_t capacity = std::min(total, block_size);
    if (capacity > fields.max_size() / point_fields ||
        capacity > indices.max_size())
      throw std::length_error("SWIG point buffers exceed the supported size");
    fields.resize(point_fields * capacity);
    indices.resize(capacity);
  });

  for (std::size_t begin = 0; begin < total;) {
    const std::size_t count = std::min(block_size, total - begin);
    local_phase("MPI shared SWIG point packing failed on a rank", [&] {
      if (rank != 0) return;
      for (std::size_t i = 0; i < count; ++i) {
        const auto& point = surface.points.at(begin + i);
        fields[10*i] = point.position.x;
        fields[10*i+1] = point.position.y;
        fields[10*i+2] = point.position.z;
        fields[10*i+3] = point.normal.x;
        fields[10*i+4] = point.normal.y;
        fields[10*i+5] = point.normal.z;
        fields[10*i+6] = point.radius;
        fields[10*i+7] = point.base_area;
        fields[10*i+8] = point.exposure;
        fields[10*i+9] = point.gaussian_exponent;
        indices[i] = static_cast<unsigned long long>(point.atom_index);
      }
    });
    MPI_Bcast(fields.data(), static_cast<int>(point_fields * count), MPI_DOUBLE,
              0, MPI_COMM_WORLD);
    MPI_Bcast(indices.data(), static_cast<int>(count), MPI_UNSIGNED_LONG_LONG,
              0, MPI_COMM_WORLD);
    local_phase("MPI shared SWIG point unpacking failed on a rank", [&] {
      for (std::size_t i = 0; i < count; ++i) {
        if (indices[i] > std::numeric_limits<std::size_t>::max())
          throw std::length_error("SWIG point owner exceeds the index range");
        const SwigSurfacePoint point{
            {fields[10*i], fields[10*i+1], fields[10*i+2]},
            {fields[10*i+3], fields[10*i+4], fields[10*i+5]},
            static_cast<std::size_t>(indices[i]), fields[10*i+6],
            fields[10*i+7], fields[10*i+8], fields[10*i+9]};
        if (!mpi_swig_surface_detail::valid_point(point, atoms))
          throw std::invalid_argument("received SWIG point has invalid fields");
        if (rank != 0) surface.points[begin + i] = point;
      }
    });
    begin += count;
  }
  if (!with_gradient) return surface;

  std::vector<unsigned long long> counts;
  local_phase("MPI shared SWIG derivative preparation failed on a rank", [&] {
    const std::size_t capacity = std::min(derivative_count, block_size);
    if (capacity > fields.max_size() / derivative_fields ||
        capacity > indices.max_size() / 2)
      throw std::length_error("SWIG derivative buffers exceed the supported size");
    fields.resize(derivative_fields * capacity);
    indices.resize(2 * capacity);
    if (rank != 0) return;
    if (static_cast<std::size_t>(world) > counts.max_size())
      throw std::length_error("SWIG derivative owner counts exceed the supported size");
    counts.assign(static_cast<std::size_t>(world), 0);
    const auto& tiles = distribution.tiles();
    for (const auto& term : root_derivatives) {
      // Last begin <= point selects the nonempty tile even when one or more
      // zero-work ranks share its begin. The distribution alone defines the
      // boundaries; geometry must not round rank weights independently.
      const auto next = std::upper_bound(
          tiles.begin(), tiles.end(), term.point_index,
          [](std::size_t point, const RangeTile& range) {
            return point < range.begin;
          });
      if (next == tiles.begin())
        throw std::invalid_argument("SWIG derivative point has no owning rank");
      const auto owner_tile = std::prev(next);
      if (term.point_index - owner_tile->begin >= owner_tile->count)
        throw std::invalid_argument("SWIG derivative point has no owning rank");
      const auto owner = static_cast<std::size_t>(owner_tile - tiles.begin());
      if (counts.at(owner) == std::numeric_limits<unsigned long long>::max())
        throw std::length_error("SWIG derivative owner count overflows");
      ++counts.at(owner);
    }
  });
  unsigned long long local_count = 0;
  MPI_Scatter(counts.data(), 1, MPI_UNSIGNED_LONG_LONG, &local_count, 1,
              MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  std::size_t expected_derivatives = 0;
  local_phase("MPI shared SWIG derivative allocation failed on a rank", [&] {
    if (local_count > std::numeric_limits<std::size_t>::max() ||
        local_count > sizes[2] ||
        local_count > surface.exposure_derivatives.max_size())
      throw std::length_error("SWIG local derivative count exceeds the supported size");
    expected_derivatives = static_cast<std::size_t>(local_count);
    surface.exposure_derivatives.reserve(expected_derivatives);
  });
  for (std::size_t begin = 0; begin < derivative_count;) {
    const std::size_t count = std::min(block_size, derivative_count - begin);
    local_phase("MPI shared SWIG derivative packing failed on a rank", [&] {
      if (rank != 0) return;
      for (std::size_t i = 0; i < count; ++i) {
        const auto& term = root_derivatives.at(begin + i);
        fields[3*i] = term.derivative.x;
        fields[3*i+1] = term.derivative.y;
        fields[3*i+2] = term.derivative.z;
        indices[2*i] = static_cast<unsigned long long>(term.point_index);
        indices[2*i+1] = static_cast<unsigned long long>(term.other_atom);
      }
    });
    MPI_Bcast(fields.data(), static_cast<int>(derivative_fields * count),
              MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(indices.data(), static_cast<int>(2 * count),
              MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    local_phase("MPI shared SWIG derivative unpacking failed on a rank", [&] {
      for (std::size_t i = 0; i < count; ++i) {
        if (indices[2*i] >= sizes[0] || indices[2*i+1] >= sizes[1] ||
            indices[2*i] > std::numeric_limits<std::size_t>::max() ||
            indices[2*i+1] > std::numeric_limits<std::size_t>::max())
          throw std::length_error("SWIG derivative index exceeds the supported range");
        const SwigExposureDerivative term{
            static_cast<std::size_t>(indices[2*i]),
            static_cast<std::size_t>(indices[2*i+1]),
            {fields[3*i], fields[3*i+1], fields[3*i+2]}};
        if (!mpi_swig_surface_detail::finite(term.derivative) ||
            term.other_atom == surface.points[term.point_index].atom_index)
          throw std::invalid_argument("received SWIG derivative has invalid fields");
        if (term.point_index >= tile.begin &&
            term.point_index - tile.begin < tile.count) {
          if (surface.exposure_derivatives.size() >= expected_derivatives)
            throw std::length_error("SWIG owned derivative count is inconsistent");
          surface.exposure_derivatives.push_back(term);
        }
      }
    });
    begin += count;
  }
  local_phase("MPI shared SWIG derivative counts disagree on a rank", [&] {
    if (surface.exposure_derivatives.size() != expected_derivatives)
      throw std::invalid_argument("SWIG owned derivative count is inconsistent");
  });
  return surface;
#else
  throw std::runtime_error("shared SWIG construction is not supported; distribute complete requests in the host");
#endif
}

} // namespace libsolvent::detail
