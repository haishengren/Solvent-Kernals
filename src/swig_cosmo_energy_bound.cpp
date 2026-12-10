#include "SolventKernals/CosmoEnergyBound.hpp"
#include "libsolvent/parallel.hpp"
#include "libsolvent/validation.hpp"
#include "swig_reciprocal_cg.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

#ifdef LIBSOLVENT_HAS_KOKKOS
#define SK_BOUND_LAMBDA KOKKOS_LAMBDA
#else
#define SK_BOUND_LAMBDA [=]
#endif

namespace SolventKernals::research {
using namespace libsolvent;
namespace rc=libsolvent::detail::reciprocal;
using detail::swig_abs;
using detail::swig_distance;
using detail::swig_exp;
using detail::swig_finite;
using detail::swig_sqrt;
namespace {
constexpr double coulomb_eV_angstrom=14.3996454784255;
constexpr double self_constant=0.79788456080286535587989211986876;
constexpr double e_over_two_sqrt_pi=0.7668131463818711; // exp(1)/(2 sqrt(pi))
}

CosmoBoundResult cosmo_energy_bound(const SolvationRequest& request,CosmoBoundOptions options) {
  if(request.model!=ModelKind::COSMO || request.continuum_cavity!=ContinuumCavity::SWIG ||
     request.continuum_solver!=ContinuumSolver::MatrixFree || request.derivatives!=DerivativeLevel::Energy ||
     !request.reaction_potential_points.empty())
    throw std::invalid_argument("the COSMO energy bound requires an energy-only matrix-free SWIG COSMO request");
  if(!(options.target_width_eV>0) || !std::isfinite(options.target_width_eV) ||
     !(options.overlap_scale>0) || !std::isfinite(options.overlap_scale))
    throw std::invalid_argument("the target energy width and overlap scale must be finite and positive");
  validate_request(request);
  validate_parallel_backend(request.parallel);
  const auto surface=swig_cavity_surface(request);
  rc::Execution ex{use_kokkos(request.parallel)};
  std::vector<rc::Site> active;std::vector<double> time;
  for(const auto& s:surface.points)if(s.exposure>0) {
    const double c=s.gaussian_exponent*self_constant,iw=1.0/s.gaussian_exponent;
    active.push_back({s.position.x,s.position.y,s.position.z,s.gaussian_exponent,iw*iw,c,s.exposure,
                      std::sqrt(s.exposure)/std::sqrt(c),active.size()});
    time.push_back(.25*iw*iw);
  }
  CosmoBoundResult out;
  const auto m=active.size();out.active_points=m;
  const auto eps=std::max(1.,request.solvent.dielectric);
  const double scale=(1.-1./eps)/(1.+request.solvent.cosmo_dielectric_offset/eps);
  if(m==0 || scale==0) {
    out.status=CosmoBoundStatus::TargetReached;out.window=CosmoEnergyWindow{};return out;
  }
  std::sort(time.begin(),time.end());
  const double median=m%2?time[m/2]:.5*time[m/2-1]+.5*time[m/2];
  const double a=options.overlap_scale*median;out.overlap_length_squared=a;
  if(!(a>0 && std::isfinite(a))) throw std::overflow_error("minorant screening length is not representable");
  rc::Execution::Array<rc::Site> sites(ex.device,m);sites.upload(active);const auto* s=sites.ptr();
  // For k>0, 1/k² >= e*a*exp(-a*k²). Its inverse Fourier transform
  // against the two Gaussian charge densities is a positive Gaussian overlap.
  // Gershgorin after exposure scaling supplies a lower spectral bound.
  const double row_defect=ex.maximum("cosmo_overlap_gershgorin",m,SK_BOUND_LAMBDA(std::size_t i){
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
  const double mu=1.-row_defect;out.spectral_floor=mu;
  if(!(mu>0)) {out.status=CosmoBoundStatus::NoPositiveMinorant;return out;}
  std::vector<ChargeSource> sources;
  for_each_electrostatic_source(request,[&](const Vec3& pos,double q){sources.push_back({pos,q});});
  rc::Execution::Array<ChargeSource> src(ex.device,sources.size());src.upload(sources);
  const auto* srcptr=src.ptr();const auto ns=sources.size();
  rc::Execution::Array<double> B(ex.device,m),X(ex.device,m),P(ex.device,m),R(ex.device,m),AP(ex.device,m);
  double *b=B.ptr(),*x=X.ptr(),*p=P.ptr(),*r=R.ptr(),*ap=AP.ptr();
  ex.each("cosmo_bound_surface_potential",m,SK_BOUND_LAMBDA(std::size_t i){
    const auto u=s[i];double V=0.;
    for(std::size_t j=0;j<ns;++j){
      const auto z=srcptr[j];const double d=swig_distance(u.x-z.position.x,u.y-z.position.y,u.z-z.position.z);
      V+=z.charge*detail::swig_gaussian_core(u.width,d).potential;
    }
    b[i]=-u.weight*V;
  });
  const double bs=ex.maximum("cosmo_bound_rhs_scale",m,SK_BOUND_LAMBDA(std::size_t i){return swig_finite(b[i])?swig_abs(b[i]):std::numeric_limits<double>::infinity();});
  if(bs==0) {out.status=CosmoBoundStatus::TargetReached;out.window=CosmoEnergyWindow{};return out;}
  const double K=.5*coulomb_eV_angstrom*scale*bs*bs;
  if(!(K>0) || !std::isfinite(K))throw std::overflow_error("COSMO energy scale is not representable");
  ex.each("cosmo_bound_init",m,SK_BOUND_LAMBDA(std::size_t i){b[i]/=bs;p[i]=r[i]=b[i];x[i]=0.;});
  auto apply=[&](const double* in,double* dest){
    ex.each("cosmo_bound_single_layer",m,SK_BOUND_LAMBDA(std::size_t i){
      const auto u=s[i]; double row=0.;
      for(std::size_t j=0;j<m;++j)if(i!=j)
        row+=rc::green(u,s[j])*s[j].weight*in[j];
      dest[i]=in[i]+u.weight*row;
    });
    ++out.gaussian_actions;
  };
  auto dot=[&](const double* v,const double* w){return ex.sum("cosmo_bound_dot",m,
      SK_BOUND_LAMBDA(std::size_t i){return rc::Pair{v[i]*w[i],0.};}).a;};
  const double bb=dot(b,b);double rr=bb;
  const double budget=std::max(0.,(options.target_width_eV*mu)/K);
  for(std::size_t step=0;;++step) {
    if(rr<=budget || step==options.max_iterations) {
      // Recompute b-Ax. A recursive CG residual cannot validate an enclosure.
      // The initial trial x=0 has Ax=0 without a traversal.
      if(step>0)apply(x,ap);
      const auto moments=ex.sum("cosmo_bound_stationary_functional",m,SK_BOUND_LAMBDA(std::size_t i){
        const double defect=step==0?b[i]:b[i]-ap[i];
        return rc::Pair{x[i]*(b[i]+defect),defect*defect};
      });
      const double upper=-K*moments.a,width=(K/mu)*moments.b,lower=upper-width;
      if(!std::isfinite(lower)||!std::isfinite(upper)||!std::isfinite(width))
        throw std::overflow_error("nonfinite COSMO energy window");
      out.iterations=step;out.normalized_residual=std::sqrt(moments.b/bb);
      out.window=CosmoEnergyWindow{lower,upper,width};
      if(width<=options.target_width_eV) {out.status=CosmoBoundStatus::TargetReached;return out;}
      if(step==options.max_iterations) {out.status=CosmoBoundStatus::IterationLimit;return out;}
      // The recursive residual understated the true defect: restart this same
      // system from the recomputed defect before taking another CG step.
      ex.each("cosmo_bound_residual_replacement",m,SK_BOUND_LAMBDA(std::size_t i){p[i]=r[i]=b[i]-ap[i];});
      rr=moments.b;
    }
    apply(p,ap);const double curvature=dot(p,ap);
    if(!(curvature>0) || !std::isfinite(curvature))throw std::runtime_error("nonpositive COSMO CG curvature");
    const double alpha=rr/curvature;
    const auto next=ex.sum("cosmo_bound_update",m,SK_BOUND_LAMBDA(std::size_t i){
      x[i]+=alpha*p[i];r[i]-=alpha*ap[i];return rc::Pair{r[i]*r[i],0.};
    }).a;
    if(!std::isfinite(next))throw std::runtime_error("COSMO energy iteration overflow");
    const double beta=next/rr;
    ex.each("cosmo_bound_search_direction",m,SK_BOUND_LAMBDA(std::size_t i){p[i]=r[i]+beta*p[i];});
    rr=next;
  }
}
} // namespace SolventKernals::research
#undef SK_BOUND_LAMBDA
