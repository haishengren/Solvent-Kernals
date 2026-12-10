#pragma once
#include "swig_reciprocal_cg.hpp"

#ifdef LIBSOLVENT_HAS_KOKKOS
#define SK_FLOOR_LAMBDA KOKKOS_LAMBDA
#else
#define SK_FLOOR_LAMBDA [=]
#endif

namespace libsolvent::detail::reciprocal {
inline std::vector<Site> active_sites(const SwigSurface& surface) {
  constexpr double self_constant=0.79788456080286535587989211986876;
  std::vector<Site> active;
  for(const auto& s:surface.points)if(s.exposure>0) {
    const double c=s.gaussian_exponent*self_constant,iw=1.0/s.gaussian_exponent;
    active.push_back({s.position.x,s.position.y,s.position.z,s.gaussian_exponent,iw*iw,c,s.exposure,
                      std::sqrt(s.exposure)/std::sqrt(c),active.size()});
  }
  return active;
}
// Requires at least one active site. The same bound serves a single fixed source
// and the entire source-space energy operator, independently of its columns.
inline double geometry_floor(Execution ex,const std::vector<Site>& active,const Site* s,
                             double scale,double& length_squared) {
  constexpr double e_over_two_sqrt_pi=0.7668131463818711;
  const auto m=active.size();
  std::vector<double> time;time.reserve(m);
  for(const auto& p:active) time.push_back(.25*p.inv_width2);
  std::sort(time.begin(),time.end());
  const double median=m%2?time[m/2]:.5*time[m/2-1]+.5*time[m/2];
  const double a=scale*median;length_squared=a;
  if(!(a>0 && std::isfinite(a))) throw std::overflow_error("minorant screening length is not representable");
  // For k>0, 1/k² >= e*a*exp(-a*k²). Its inverse Fourier transform
  // against the two Gaussian charge densities is a positive Gaussian overlap.
  // Gershgorin after exposure scaling supplies a lower spectral bound.
  const double row_defect=ex.maximum("cosmo_overlap_gershgorin",m,SK_FLOOR_LAMBDA(std::size_t i){
    const auto u=s[i];double off=0.,diag=0.;
    for(std::size_t j=0;j<m;++j) {
      const auto v=s[j];const double tau=a+.25*(u.inv_width2+v.inv_width2);
      const double pref=(e_over_two_sqrt_pi*a/tau)*(u.weight*v.weight/swig_sqrt(tau));
      if(i==j)diag=pref;
      else {
        const auto dx=u.x-v.x,dy=u.y-v.y,dz=u.z-v.z;
        const double d=swig_distance(dx,dy,dz)/swig_sqrt(tau);
        off+=pref*swig_exp(-.25*d*d);
      }
    }
    // min_i(1-F_i+diag_i-off_i) = 1-max_i(F_i-diag_i+off_i).
    const double g=u.exposure-diag+off;
    return swig_finite(g)?g:std::numeric_limits<double>::infinity();
  });
  return 1.-row_defect;
}
} // namespace libsolvent::detail::reciprocal
#undef SK_FLOOR_LAMBDA
