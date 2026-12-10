#pragma once

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstddef>

namespace libsolvent::detail {

// Kokkos 5.3 uses the policy's index type for MDRange bounds; earlier
// versions used a signed array even for size_t policies.
inline auto rism_bound(std::size_t value) {
  using Policy = Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::size_t>>;
  return static_cast<Policy::point_type::value_type>(value);
}

// tile_size is a total work-item budget, not an edge length. Applying it to
// every spatial axis would launch 128^3 work items with the default options,
// which exceeds GPU thread-block limits. Batch/halo axes stay at one.
template <int SpatialDimensions>
std::size_t rism_tile_edge(std::size_t requested_budget) {
  using Policy = Kokkos::MDRangePolicy<Kokkos::Rank<SpatialDimensions>,
                                      Kokkos::IndexType<std::size_t>>;
  typename Policy::point_type lower{};
  typename Policy::point_type upper{};
  for (int axis = 0; axis < SpatialDimensions; ++axis) upper[axis] = 1;
  const Policy probe(lower, upper);
  const std::size_t budget = std::max<std::size_t>(
      1, std::min(requested_budget,
                  static_cast<std::size_t>(probe.max_total_tile_size())));

  // Find floor(budget^(1/d)) without floating-point rounding or an
  // overflowing power/product. The backend limit bounds the search.
  std::size_t lower_edge = 1;
  std::size_t upper_edge = budget;
  while (lower_edge < upper_edge) {
    const std::size_t edge = lower_edge + (upper_edge - lower_edge + 1) / 2;
    std::size_t remaining = budget;
    bool fits = true;
    for (int axis = 0; axis < SpatialDimensions; ++axis) {
      if (edge > remaining) {
        fits = false;
        break;
      }
      remaining /= edge;
    }
    if (fits) lower_edge = edge;
    else upper_edge = edge - 1;
  }
  return lower_edge;
}

} // namespace libsolvent::detail
