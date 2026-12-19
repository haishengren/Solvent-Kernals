#pragma once

#include <Kokkos_Core.hpp>

namespace libsolvent::detail {
// Twice the ideal density entropy above its quadratic expansion, only
// in depleted cells. Use its series near bulk to avoid cancellation.
KOKKOS_INLINE_FUNCTION
double entropy_deficit(double d) {
  if (d <= 0.) return 0.;
  if (d >= 1.) return 1.; // empty cell, up to the unmixed closure defect
  if (d < .001)
    return d*d*d*(1./3 + d*(1./6 + d*(1./10 + d*(1./15 + d/21))));
  return 2.*(1.-d)*Kokkos::log1p(-d) + d*(2.-d);
}

// Site weights can be densities or densities multiplied by one cell volume.
// Reduce over cells, not sites: average the density BEFORE taking the cube.
template <class Execution, class Field, class Weights>
double oz_depletion_volume(const Execution &execution, const Field &h,
                           const Weights &weights, std::size_t cells, double dv) {
  using Range = Kokkos::RangePolicy<Execution, Kokkos::IndexType<std::size_t>>;
  double sum = 0.;
  Kokkos::parallel_reduce("oz_cubic_depletion", Range(execution, 0, cells),
      KOKKOS_LAMBDA(std::size_t i, double &value) {
        double numerator = 0., denominator = 0.;
        for (std::size_t s = 0; s < weights.extent(0); ++s) {
          double w;
          if constexpr (requires { weights(s).density; })
            w = weights(s).density;
          else
            w = weights(s);
          numerator -= w * h(i + s * cells);
          denominator += w;
        }
        const double deficit = numerator / denominator;
        value += deficit * deficit * deficit;
      }, sum);
  return dv * sum;
}
} // namespace libsolvent::detail
