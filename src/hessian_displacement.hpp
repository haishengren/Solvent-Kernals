#pragma once

#include "libsolvent/types.hpp"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace libsolvent::detail {

inline double& cartesian_coordinate(Vec3& position, std::size_t axis) {
  return axis == 0 ? position.x : (axis == 1 ? position.y : position.z);
}

inline std::pair<double, double> displaced_coordinates(double center, double step) {
  const double plus = center + step, minus = center - step;
  if (!std::isfinite(center) || !std::isfinite(plus) || !std::isfinite(minus) ||
      plus <= center || minus >= center)
    throw std::invalid_argument("finite-difference Hessian displacement is not representable");
  return {plus, minus};
}

inline void validate_reference_gradient(const SolvationResult& result, std::size_t atoms) {
  if (result.gradient.size() != atoms)
    throw std::runtime_error("finite-difference Hessian gradient size does not match the molecule");
  for (const auto& v : result.gradient) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
      throw std::runtime_error("finite-difference Hessian gradient contains a non-finite entry");
  }
}

inline double hessian_entry(const Vec3& plus, const Vec3& minus, std::size_t axis, double step) {
  const double diff = axis == 0 ? plus.x - minus.x :
                      axis == 1 ? plus.y - minus.y : plus.z - minus.z;
  const double value = diff / (2.0 * step);
  if (!std::isfinite(value))
    throw std::runtime_error("finite-difference Hessian contains a non-finite entry");
  return value;
}
} // namespace libsolvent::detail
