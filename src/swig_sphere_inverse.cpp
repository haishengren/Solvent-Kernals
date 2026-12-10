#include "swig_sphere_inverse.hpp"
#include <algorithm>
#include <numbers>

namespace libsolvent::detail {
const std::vector<double>& swig_unit_inverse() {
  static const auto inverse=[] {
    constexpr auto n=swig_sphere_size;
    SolvationRequest rq;
    rq.continuum_cavity=ContinuumCavity::SWIG;
    rq.solvent.probe_radius=0.;
    rq.molecule.atoms={{1,0.,1.,{0.,0.,0.}}};
    const auto pts=swig_cavity_surface(rq).points;
    if(pts.size()!=n) throw std::logic_error("Unexpected SWIG unit sphere rule");
    std::vector<double> lower(n*n,0.),linv(n*n,0.),result(n*n);
    const double self_scale=std::sqrt(2./std::numbers::pi);
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<=i;++j) {
      const double zi=pts[i].gaussian_exponent,zj=pts[j].gaussian_exponent;
      const double r=norm(pts[i].position-pts[j].position);
      double value=i==j ? 1. : gaussian_coulomb_kernel(combined_gaussian_exponent(zi,zj),r).potential/
                                (self_scale*std::sqrt(zi*zj));
      for(std::size_t k=0;k<j;++k)value-=lower[i*n+k]*lower[j*n+k];
      if(i==j){
        if(!(value>0.))throw std::runtime_error("SWIG unit-sphere Gram is not positive definite");
        lower[i*n+i]=std::sqrt(value);
      } else lower[i*n+j]=value/lower[j*n+j];
    }
    // The only factorization in this preconditioner is a fixed 302 x 302 one.
    // Form the inverse once so applying it to all atoms/RHS is one GEMM.
    for(std::size_t i=0;i<n;++i){
      linv[i*n+i]=1./lower[i*n+i];
      for(std::size_t k=0;k<i;++k){
        const double f=-lower[i*n+k]/lower[i*n+i];
        for(std::size_t j=0;j<=k;++j)linv[i*n+j]+=f*linv[k*n+j];
      }
    }
    for(std::size_t k=0;k<n;++k)for(std::size_t i=0;i<=k;++i)
      for(std::size_t j=0;j<=i;++j)result[i*n+j]+=linv[k*n+i]*linv[k*n+j];
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<i;++j)result[j*n+i]=result[i*n+j];
    return result;
  }();
  return inverse;
}
} // namespace libsolvent::detail
