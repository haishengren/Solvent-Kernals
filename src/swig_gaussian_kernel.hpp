#pragma once

#include "libsolvent/swig.hpp"
#include <cmath>
#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#define LIBSOLVENT_SWIG_INLINE KOKKOS_INLINE_FUNCTION
#else
#define LIBSOLVENT_SWIG_INLINE inline
#endif

namespace libsolvent::detail {
LIBSOLVENT_SWIG_INLINE double swig_sqrt(double x) {
#ifdef LIBSOLVENT_HAS_KOKKOS
  return Kokkos::sqrt(x);
#else
  return std::sqrt(x);
#endif
}
LIBSOLVENT_SWIG_INLINE double swig_exp(double x) {
#ifdef LIBSOLVENT_HAS_KOKKOS
  return Kokkos::exp(x);
#else
  return std::exp(x);
#endif
}
LIBSOLVENT_SWIG_INLINE double swig_erf(double x) {
#ifdef LIBSOLVENT_HAS_KOKKOS
  return Kokkos::erf(x);
#else
  return std::erf(x);
#endif
}
LIBSOLVENT_SWIG_INLINE bool swig_finite(double x) {
#ifdef LIBSOLVENT_HAS_KOKKOS
  return Kokkos::isfinite(x);
#else
  return std::isfinite(x);
#endif
}
LIBSOLVENT_SWIG_INLINE double swig_abs(double x) { return x < 0.0 ? -x : x; }
LIBSOLVENT_SWIG_INLINE double swig_distance(double x, double y, double z) {
  double scale = swig_abs(x);
  if (swig_abs(y) > scale) scale = swig_abs(y);
  if (swig_abs(z) > scale) scale = swig_abs(z);
  if (scale == 0.0) return 0.0;
  if (!swig_finite(scale)) return scale;
  x /= scale; y /= scale; z /= scale;
  return scale*swig_sqrt(x*x+y*y+z*z);
}
LIBSOLVENT_SWIG_INLINE double swig_combined_exponent(double first, double second) {
  const double smaller = first < second ? first : second;
  const double larger = first < second ? second : first;
  const double ratio = smaller/larger;
  return smaller/swig_sqrt(1.0+ratio*ratio);
}
// Validated callers supply finite positive exponents and finite nonnegative
// distances. This core has no exceptions and is shared by host/device kernels.
LIBSOLVENT_SWIG_INLINE GaussianCoulombKernel swig_gaussian_core(double exponent, double distance) {
  constexpr double sqrt_pi = 1.7724538509055160272981674833411;
  const double t = exponent*distance;
  GaussianCoulombKernel result;
  if (t < 0.05) {
    const double t2=t*t, e2=exponent*exponent;
    result.potential=2.0*exponent/sqrt_pi*(1.0+t2*(-1.0/3.0+t2*(1.0/10.0+
        t2*(-1.0/42.0+t2*(1.0/216.0+t2*(-1.0/1320.0+t2/9360.0))))));
    result.radial_coefficient=exponent*e2/sqrt_pi*(4.0/3.0+t2*(-4.0/5.0+
        t2*(2.0/7.0+t2*(-2.0/27.0+t2*(1.0/66.0-t2/390.0)))));
    result.radial_derivative_over_distance=exponent*e2*e2/sqrt_pi*(-8.0/5.0+
        t2*(8.0/7.0+t2*(-4.0/9.0+t2*(4.0/33.0-t2/39.0))));
  } else {
    const double inverse=1.0/distance, inverse2=inverse*inverse;
    const double exponential=swig_finite(t)?swig_exp(-t*t):0.0;
    const double erf_value=swig_erf(t);
    const double correction=exponential==0.0?0.0:2.0*t*exponential/sqrt_pi;
    result.potential=erf_value*inverse;
    result.radial_coefficient=(erf_value-correction)*inverse*inverse2;
    const double term=exponential==0.0?0.0:4.0*exponent*exponent*exponent*exponential/sqrt_pi;
    result.radial_derivative_over_distance=(term-3.0*result.radial_coefficient)*inverse2;
  }
  return result;
}
// A matrix-vector action needs one coefficient, not the full derivative jet.
// For t >= 8, erfc(t) + 2*t*exp(-t*t)/sqrt(pi) < 1.5e-27, already
// below half the binary64 gap immediately below 1. Both the potential
// numerator and the radial numerator therefore round to exactly 1.
LIBSOLVENT_SWIG_INLINE double swig_action_coefficient(double exponent, double distance,
                                                      bool single_layer) {
  const double t = exponent*distance;
  if (t >= 8.0) {
    const double inverse = 1.0/distance;
    return single_layer ? inverse : inverse*(inverse*inverse);
  }
  if (single_layer && t >= 0.05)
    return swig_erf(t)*(1.0/distance);
  const auto g = swig_gaussian_core(exponent, distance);
  return single_layer ? g.potential : g.radial_coefficient;
}
} // namespace libsolvent::detail

#undef LIBSOLVENT_SWIG_INLINE
