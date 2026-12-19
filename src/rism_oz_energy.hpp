#pragma once
#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace libsolvent::detail {
#ifdef LIBSOLVENT_HAS_KOKKOS
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
double oz_energy_integrand(double h, double c, double k0, double argument,
                           double g, bool hnc, bool stationary, bool pse2 = false) {
  const double common = -c - 0.5 * h * c - 0.5 * k0 * c;
  if (pse2 && argument > 0.0) {
    // H(a) = a + a^2/2, primitive a^2/2 + a^3/6. At the solution
    // h-a = a^2/2; the conventional and stationary forms coincide.
    const double cubic = argument * argument * argument / 6.;
    if (!stationary) return common + 0.5 * h * h - cubic;
    const double defect = argument - h;
    return common - defect * (1.0 + h + 0.5 * defect) - cubic;
  }
  if (!stationary)
    return (hnc || h < 0.0 ? 0.5 * h * h : 0.0) - c - 0.5 * h * c - 0.5 * k0 * c;

  // Integrate the closure in its argument a, not in h. The stationary
  // expression is -b - integral_0^a H(x)dx + h(h-c)/2 - k0*c/2,
  // a=b+h-c. Cancel b analytically even inside a very repulsive core.
  if (hnc || argument < 0.0)
    return common + 0.5 * h * h + ((1.0 + h) - g);
  const double defect = argument - h;
  return common - defect * (1.0 + h + 0.5 * defect);
}
} // namespace libsolvent::detail
