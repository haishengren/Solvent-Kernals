#include "SolventKernals/CosmoChargeEquilibrium.hpp"
#include "charge_space_modes.hpp"
#include <stdexcept>

namespace SolventKernals::research {
namespace {
using Vector=std::vector<double>;
struct Quadratic {
  double c;
  Vector b,H;
  double value(const Vector& x) const {
    long double e=c;
    for(std::size_t j=0;j<x.size();++j){
      long double row=b[j];
      for(std::size_t k=0;k<x.size();++k)row+=.5L*H[j*x.size()+k]*x[k];
      e+=x[j]*row;
    }
    return static_cast<double>(e);
  }
  // Solve Hx=-b; positivity was tested on the lower envelope before entry.
  Vector minimizer() const {
    const auto n=b.size();
    Vector L=H,x=b;
    for(std::size_t i=0;i<n;++i){
      for(std::size_t j=0;j<=i;++j){
        double v=L[i*n+j];for(std::size_t k=0;k<j;++k)v-=L[i*n+k]*L[j*n+k];
        if(i==j){
          if(!(v>0.))throw std::runtime_error("numerical Cholesky failure in stable charge envelope");
          L[i*n+i]=std::sqrt(v);
        }else L[i*n+j]=v/L[j*n+j];
      }
      double v=-x[i];for(std::size_t k=0;k<i;++k)v-=L[i*n+k]*x[k];x[i]=v/L[i*n+i];
    }
    for(std::size_t i=n;i-->0;){
      double v=x[i];for(std::size_t k=i+1;k<n;++k)v-=L[k*n+i]*x[k];x[i]=v/L[i*n+i];
    }
    return x;
  }
};

} // namespace

CosmoEquilibriumResult equilibrate_cosmo_charges(const CosmoResponseFamily& f,const QuadraticChargeHost& host) {
  const auto m=f.source_count,n=host.linear_eV.size();
  if(m==0||n!=m-1 || (m>Vector().max_size()/m) || host.hessian_eV.size()!=n*n)
    throw std::invalid_argument("charge equilibration needs a background and one family mode per host variable");
  if(!std::isfinite(host.constant_eV))throw std::invalid_argument("invalid host energy offset");
  for(double x:host.linear_eV)if(!std::isfinite(x))throw std::invalid_argument("invalid linear charge coefficient");
  for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j){
    const auto h=host.hessian_eV[i*n+j];
    if(!std::isfinite(h)||h!=host.hessian_eV[j*n+i])
      throw std::invalid_argument("charge hardness matrix must be finite and symmetric");
  }
  CosmoEquilibriumResult out;
  if(f.status==CosmoFamilyStatus::NoPositiveMinorant)return out;
  if(f.upper_matrix_eV.size()!=m*m || f.width_matrix_eV.size()!=m*m)
    throw std::invalid_argument("incomplete COSMO response family");
  const auto assemble=[&](bool lower){
    const auto get=[&](std::size_t i,std::size_t j){
      return f.upper_matrix_eV[i*m+j]-(lower?f.width_matrix_eV[i*m+j]:0.);
    };
    Quadratic p{host.constant_eV+get(0,0),host.linear_eV,host.hessian_eV};
    for(std::size_t i=0;i<n;++i){
      p.b[i]+=2*get(i+1,0);
      for(std::size_t j=0;j<n;++j)p.H[i*n+j]+=2*get(i+1,j+1);
    }
    return p;
  };
  const auto lo=assemble(true),hi=assemble(false);
  if(n==0){
    out.status=CosmoEquilibriumStatus::Stable;
    out.stable=CosmoStableEquilibrium{lo.c,hi.c,f.width_matrix_eV[0],0.,{}};return out;
  }
  const auto ml=libsolvent::detail::charge_space::symmetric_modes(lo.H,n);
  double magnitude=0.;
  // Include the operands of the hardness sum: cancellation near a polarization
  // instability must not create an apparently positive curvature from roundoff.
  for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j){
    const auto k=(i+1)*m+j+1;
    magnitude=std::max(magnitude,std::abs(host.hessian_eV[i*n+j])+2*std::abs(f.upper_matrix_eV[k])+2*std::abs(f.width_matrix_eV[k]));
  }
  const double guard=64*std::numeric_limits<double>::epsilon()*n*magnitude;
  out.lower_curvature_eV=ml.floor-guard;
  if(out.lower_curvature_eV>0.){
    auto xl=lo.minimizer(),xu=hi.minimizer();
    // Compute U(xu)-min L without subtracting two large total energies.
    // For any approximate xl, L(xu)-L(xl) = g_l^T d + d^T H_l d/2.
    Vector q{1.};q.insert(q.end(),xu.begin(),xu.end());
    long double width=0.,r2=0.;
    for(std::size_t i=0;i<m;++i)for(std::size_t j=0;j<m;++j)
      width+=static_cast<long double>(q[i])*f.width_matrix_eV[i*m+j]*q[j];
    for(std::size_t i=0;i<n;++i){
      long double r=lo.b[i],hd=0.;
      for(std::size_t j=0;j<n;++j){
        r+=static_cast<long double>(lo.H[i*n+j])*xl[j];
        hd+=static_cast<long double>(lo.H[i*n+j])*(xu[j]-xl[j]);
      }
      width+=(xu[i]-xl[i])*(r+.5L*hd);r2+=r*r;
    }
    width=std::max(0.L,width+r2/(2*out.lower_curvature_eV));
    const double upper=hi.value(xu),lower=static_cast<double>(static_cast<long double>(upper)-width);
    if(!std::isfinite(lower)||!std::isfinite(upper)||!std::isfinite(width))
      throw std::overflow_error("charge equilibrium energy overflow");
    const double radius=static_cast<double>(std::sqrt(2*width/out.lower_curvature_eV));
    out.status=CosmoEquilibriumStatus::Stable;
    out.stable=CosmoStableEquilibrium{lower,upper,static_cast<double>(width),radius,std::move(xu)};
  }else{
    const auto eig=libsolvent::detail::charge_space::symmetric_modes(hi.H,n);
    const auto k=eig.order.back();Vector d(n);
    for(std::size_t i=0;i<n;++i)d[i]=eig.vectors[i*n+k];
    long double rayleigh=0.;
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j)
      rayleigh+=static_cast<long double>(d[i])*hi.H[i*n+j]*d[j];
    if(rayleigh < -guard){
      out.status=CosmoEquilibriumStatus::NegativeCurvature;
      out.witness_curvature_eV=static_cast<double>(rayleigh);
      out.instability_direction=std::move(d);
    }
  }
  return out;
}
} // namespace SolventKernals::research
