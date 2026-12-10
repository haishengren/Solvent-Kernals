#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace libsolvent::detail {

// Central differences of a first derivative are mathematically symmetric,
// but finite precision and backend reduction order can leave H_ij and H_ji
// differing by roundoff.  The public contract exposes a Cartesian Hessian,
// so all numerical reference paths apply the same projection before export.
// The diagonal is preserved and each off-diagonal pair is replaced by its
// arithmetic mean.  Callers have already validated the dimensions; this
// helper repeats the size check to keep internal displacement paths safe.
inline void symmetrize_hessian(std::vector<double>& hessian,
                               std::size_t degrees) {
  if (degrees != 0 && degrees > std::numeric_limits<std::size_t>::max() /
                                  degrees)
    throw std::length_error("Hessian dimension overflows during symmetrization");
  if (hessian.size() != degrees * degrees)
    throw std::invalid_argument("Hessian storage does not match its Cartesian dimension");
  for (std::size_t row = 0; row < degrees; ++row) {
    for (std::size_t column = row + 1; column < degrees; ++column) {
      const std::size_t upper = row * degrees + column;
      const std::size_t lower = column * degrees + row;
      const double average = 0.5 * (hessian[upper] + hessian[lower]);
      hessian[upper] = average;
      hessian[lower] = average;
    }
  }
}

} // namespace libsolvent::detail
