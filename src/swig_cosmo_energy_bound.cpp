#include "SolventKernals/CosmoEnergyBound.hpp"
#include "libsolvent/parallel.hpp"
#include "libsolvent/validation.hpp"
#include "swig_geometry_floor.hpp"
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
  const auto active=rc::active_sites(surface);
  CosmoBoundResult out;
  const auto m=active.size();out.active_points=m;
  const auto eps=std::max(1.,request.solvent.dielectric);
  const double scale=(1.-1./eps)/(1.+request.solvent.cosmo_dielectric_offset/eps);
  if(m==0 || scale==0) {
    out.status=CosmoBoundStatus::TargetReached;out.window=CosmoEnergyWindow{};return out;
  }
  rc::Execution::Array<rc::Site> sites(ex.device,m);sites.upload(active);const auto* s=sites.ptr();
  const auto mu=rc::geometry_floor(ex,active,s,options.overlap_scale,out.overlap_length_squared);
  out.spectral_floor=mu;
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
