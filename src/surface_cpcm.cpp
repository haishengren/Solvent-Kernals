#include "SolventKernals/SurfaceCpcm.hpp"
#include "swig_gaussian_kernel.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SolventKernals {
namespace {
constexpr double ke = 14.3996454784255;
using V = std::vector<double>;
double inner(const double* a, const double* b, std::size_t n) {
  double s0=0,s1=0,s2=0,s3=0;
  std::size_t i=0;
  for (; i+3<n; i+=4) {
    s0+=a[i]*b[i]; s1+=a[i+1]*b[i+1]; s2+=a[i+2]*b[i+2]; s3+=a[i+3]*b[i+3];
  }
  for (; i<n; ++i) s0+=a[i]*b[i];
  return (s0+s1)+(s2+s3);
}
double dotv(const V& a, const V& b) { return inner(a.data(),b.data(),a.size()); }
void add(V& dst,const V& src,double v) {
  for(std::size_t i=0;i<dst.size();++i) dst[i]+=v*src[i];
}
}
SurfaceCpcmPlan::SurfaceCpcmPlan(const std::vector<libsolvent::Vec3>& xyz,
  const V& zeta,const V& exposure,double eps,std::size_t capacity)
  : count_(xyz.size()), capacity_(capacity), factor_(1.-1./eps) {
  using namespace libsolvent::detail;
  if(zeta.size()!=count_ || exposure.size()!=count_ || !(eps>=1.))
    throw std::invalid_argument("invalid C-PCM surface size or dielectric");
  for(std::size_t i=0;i<count_;++i) {
    const auto p=xyz[i]; const double f=exposure[i],z=zeta[i];
    if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)||
       !std::isfinite(z)||!(z>0)||!(f>=0 && f<=1))
      throw std::invalid_argument("invalid C-PCM center, exponent or switching exposure");
    if(f>0) { active_.push_back(i); scale_.push_back(std::sqrt(f)/std::sqrt(.79788456080286535588*z)); }
  }
  const auto n=active_.size();
  if(n && n>matrix_.max_size()/n) throw std::length_error("C-PCM surface matrix too large");
  matrix_.resize(n*n);
  for(std::size_t i=0;i<n;++i) {
    const auto k=active_[i]; matrix_[i*n+i]=1;
    for(std::size_t j=0;j<i;++j) {
      const auto l=active_[j];
      const auto d=swig_distance(xyz[k].x-xyz[l].x,xyz[k].y-xyz[l].y,xyz[k].z-xyz[l].z);
      const double g=swig_action_coefficient(swig_combined_exponent(zeta[k],zeta[l]),d,true);
      matrix_[i*n+j]=matrix_[j*n+i]=scale_[i]*scale_[j]*g;
    }
  }
}
V SurfaceCpcmPlan::matvec(const V& x) const {
  const auto n=x.size(); V y(n);
  for(std::size_t i=0;i<n;++i) y[i]=inner(matrix_.data()+i*n,x.data(),n);
  return y;
}
SurfaceCpcmResponse SurfaceCpcmPlan::apply(const V& potential,double tol) {
  return apply_factored(potential,tol,{});
}
SurfaceCpcmResponse SurfaceCpcmPlan::apply_factored(const V& potential,double tol,
                                                       std::span<const double> lower) {
  if(!lower.empty() && lower.size()!=matrix_.size())
    throw std::invalid_argument("invalid C-PCM factor size");
  if(potential.size()!=count_ || !(tol>0 && tol<1))
    throw std::invalid_argument("invalid surface potential length or solver tolerance");
  for(double v:potential) if(!std::isfinite(v)) throw std::invalid_argument("nonfinite surface potential");
  SurfaceCpcmResponse out; out.charges_e.resize(count_);
  const auto n=active_.size(); V b(n),x(n);
  // Normalize the RHS: tolerance is relative in the symmetrically scaled
  // coordinates, and does not depend on the potential unit or magnitude.
  double best=0;
  for(std::size_t i=0;i<n;++i) {
    b[i]=-scale_[i]*(potential[active_[i]]/ke); best=std::max(best,std::abs(b[i]));
  }
  if(best==0 || factor_==0) return out;
  for(auto& e:b)e/=best;
  if(!lower.empty()) {
    // L y = b, then L^T x = y. Traverse both triangles by contiguous rows.
    for(std::size_t i=0;i<n;++i) {
      const double* row=lower.data()+i*n;
      if(!(row[i]>0.) || !std::isfinite(row[i]))
        throw std::invalid_argument("invalid C-PCM Cholesky diagonal");
      x[i]=(b[i]-inner(row,x.data(),i))/row[i];
    }
    for(std::size_t i=n;i-->0;) {
      const double* row=lower.data()+i*n;
      const double q=x[i]/row[i];
      x[i]=q;
      for(std::size_t j=0;j<i;++j) x[j]-=q*row[j];
    }
    for(double e:x) if(!std::isfinite(e)) throw std::runtime_error("nonfinite C-PCM trial solution");
  } else {
    for(std::size_t j=0;j<history_.size();++j) add(x,history_[j],dotv(history_[j],b));
  }
  auto ax=matvec(x); V r=b; add(r,ax,-1); V p=r;
  double rr=dotv(r,r); const double bb=dotv(b,b),limit=tol*tol*bb;
  for(std::size_t iter=0;rr>limit;++iter) {
    if(iter>=4*n+32) throw std::runtime_error("C-PCM CG did not reach true residual tolerance");
    const auto ap=matvec(p); const double pap=dotv(p,ap);
    if(!(pap>0) || !std::isfinite(pap)) throw std::runtime_error("C-PCM surface not positive definite");
    const double alpha=rr/pap; add(x,p,alpha); add(r,ap,-alpha);
    const double old=rr; rr=dotv(r,r); out.iterations=iter+1;
    if(rr<=limit) {
      ax=matvec(x); r=b; add(r,ax,-1); rr=dotv(r,r);
      if(rr<=limit) break;
      p=r; continue;
    }
    const double beta=rr/old;
    for(std::size_t i=0;i<n;++i)p[i]=r[i]+beta*p[i];
  }
  out.relative_residual=std::sqrt(rr/bb);
  if(!std::isfinite(out.relative_residual)) throw std::runtime_error("nonfinite C-PCM residual");
  for(std::size_t i=0;i<n;++i) out.charges_e[active_[i]]=factor_*best*scale_[i]*x[i];
  out.polarization_eV=.5*dotv(out.charges_e,potential);
  // Galerkin/recycled CG: A-orthonormal stored solutions are an initial
  // guess only. They never replace the recomputed residual acceptance test.
  if(lower.empty() && capacity_) {
    const double initial=dotv(x,ax);
    for(int pass=0;pass<2;++pass) for(std::size_t j=0;j<history_.size();++j) {
      const double c=dotv(x,images_[j]); add(x,history_[j],-c); add(ax,images_[j],-c);
    }
    const double rem=dotv(x,ax);
    if(rem>1e-20*initial && rem>0) {
      const double norm=1/std::sqrt(rem);
      for(std::size_t i=0;i<n;++i){x[i]*=norm; ax[i]*=norm;}
      if(history_.size()==capacity_) {history_.erase(history_.begin());images_.erase(images_.begin());}
      history_.push_back(std::move(x)); images_.push_back(std::move(ax));
    }
  }
  return out;
}
} // namespace SolventKernals
