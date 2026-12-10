// Internal single-worker SWIG solver. See docs/reciprocal-swig.md.
#pragma once

#include "swig_matrix_free.hpp"
#include "swig_gaussian_kernel.hpp"
#include "continuum_krylov.hpp"
#include "swig_sphere_inverse.hpp"
#include <memory>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace libsolvent::detail::reciprocal {

struct Pair { double a{}, b{}; };
struct Site { double x,y,z,width,inv_width2,self,exposure,weight; std::size_t original; };

// One scientific implementation, two storage/execution policies. On the serial
// route the arrays are ordinary host allocations and Kokkos need not be started.
struct Execution {
  bool device;
  template<class T> struct Array {
    std::vector<T> h;
#ifdef LIBSOLVENT_HAS_KOKKOS
    Kokkos::View<T*> d;
#endif
    Array(bool device, std::size_t n) {
#ifdef LIBSOLVENT_HAS_KOKKOS
      if(device) { d=Kokkos::View<T*>("swig_reciprocal_workspace",n); return; }
#endif
      h.resize(n);
    }
    T* ptr() {
#ifdef LIBSOLVENT_HAS_KOKKOS
      if(d.data()) return d.data();
#endif
      return h.data();
    }
    void upload(const std::vector<T>& v) {
#ifdef LIBSOLVENT_HAS_KOKKOS
      if(d.data()) {
        auto m=Kokkos::create_mirror_view(d);
        std::copy(v.begin(),v.end(),m.data()); Kokkos::deep_copy(d,m); return;
      }
#endif
      h=v;
    }
  };
  template<class F> void each(const char* name, std::size_t n,F fn) const {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(device) {Kokkos::parallel_for(name,BoundaryDevicePolicy(0,n),fn);return;}
#endif
    for(std::size_t i=0;i<n;++i)fn(i);
  }
  template<class F> Pair sum(const char* name,std::size_t n,F term) const {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(device) {
      double a=0,b=0;
      Kokkos::parallel_reduce(name,BoundaryDevicePolicy(0,n),
        KOKKOS_LAMBDA(std::size_t i,double& x,double& y) {
          const auto t=term(i); x+=t.a; y+=t.b;
        },Kokkos::Sum<double>(a),Kokkos::Sum<double>(b)); return {a,b};
    }
#endif
    long double a=0,b=0;
    for(std::size_t i=0;i<n;++i){const auto t=term(i); a+=t.a;b+=t.b;}
    return {static_cast<double>(a),static_cast<double>(b)};
  }
  template<class F> double maximum(const char* name,std::size_t n,F fn) const {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(device && n) {
      double value=0;
      Kokkos::parallel_reduce(name,BoundaryDevicePolicy(0,n),
        KOKKOS_LAMBDA(std::size_t i,double& x){const double t=fn(i);if(t>x)x=t;},
        Kokkos::Max<double>(value));return value;
    }
#endif
    double value=0;for(std::size_t i=0;i<n;++i)value=std::max(value,fn(i));return value;
  }
  void fence() const {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(device) Kokkos::fence("SWIG reciprocal traversal complete");
#endif
  }
};

#ifdef LIBSOLVENT_HAS_KOKKOS
#define SK_RC_LAMBDA KOKKOS_LAMBDA
KOKKOS_INLINE_FUNCTION
#else
#define SK_RC_LAMBDA [=]
inline
#endif
double green(const Site& a,const Site& b) {
  const double x=a.x-b.x,y=a.y-b.y,z=a.z-b.z,r2=x*x+y*y+z*z;
  const double width2=a.inv_width2+b.inv_width2;
  // Above t=8 the binary64 numerator is already one. Keep the scaled norm
  // for near-coincidence and extremes where a square is not representable.
  if(width2>0 && r2>=64.0*width2 && swig_finite(r2))
    return 1.0/swig_sqrt(r2);
  return swig_action_coefficient(swig_combined_exponent(a.width,b.width),
                                 swig_distance(x,y,z),true);
}

struct Status { std::size_t steps{}; double residual{}; };
inline Status solve(const Execution ex,const SwigSurface& surface,
                    const BoundaryDistribution& distribution,const ContinuumIterationOptions& opt,
                    const double* y,const double* potential,double* amplitude,double* adjoint,
                    bool fuse,bool use_sphere,SwigReciprocalWork& work) {
  if(distribution.distributed())
    throw std::invalid_argument("reciprocal SWIG works on a complete host-assigned surface");
  const std::size_t n=surface.points.size();
  const bool dual=adjoint!=nullptr;
  std::vector<Site> full,active; full.reserve(n); active.reserve(n);
  for(const auto& p:surface.points) {
    const double c=p.gaussian_exponent*0.79788456080286535587989211986876;
    const double iw=1.0/p.gaussian_exponent;
    Site s{p.position.x,p.position.y,p.position.z,p.gaussian_exponent,iw*iw,c,p.exposure,
           std::sqrt(p.exposure)/std::sqrt(c),full.size()};
    full.push_back(s); if(s.exposure>0)active.push_back(s);
  }
  const auto m=active.size();work={};work.active_points=m;
  Execution::Array<Site> fs(ex.device,n),as(ex.device,m); fs.upload(full);as.upload(active);
  const auto* f=fs.ptr();const auto* a=as.ptr();
  Execution::Array<Pair> X(ex.device,m),P(ex.device,m),R(ex.device,m),AP(ex.device,m),Q(ex.device,m);
  auto *x=X.ptr(),*p=P.ptr(),*r=R.ptr(),*ap=AP.ptr(),*q=Q.ptr();
  // Normalize each physical RHS before forming its scalar products, not each
  // exposure. Tiny switching factors never appear in a denominator.
  double ys=ex.maximum("swig_primal_scale",n,SK_RC_LAMBDA(std::size_t i){return swig_abs(y[i]);});
  double vs=dual?ex.maximum("swig_dual_scale",n,SK_RC_LAMBDA(std::size_t i){return swig_abs(potential[i]);}):1.0;
  if(ys==0)ys=1;
  if(vs==0)vs=1;
  ex.each("swig_reciprocal_rhs",m,SK_RC_LAMBDA(std::size_t i){
    const auto s=a[i];r[i]={s.weight*(y[s.original]/ys),dual?s.weight*(potential[s.original]/vs):0.0};x[i]={};
  });
  const Pair gram=ex.sum("swig_rhs_projection",m,SK_RC_LAMBDA(std::size_t i){
    return Pair{r[i].a*r[i].a,r[i].a*r[i].b};});
  const double theta=gram.a>0?gram.b/gram.a:0.0;
  const auto original=ex.sum("swig_weighted_rhs_norms",m,SK_RC_LAMBDA(std::size_t i){
    return Pair{r[i].a*r[i].a,r[i].b*r[i].b};});
  ex.each("swig_remove_shared_direction",m,SK_RC_LAMBDA(std::size_t i){
    r[i].b-=theta*r[i].a;p[i]=r[i];
  });
  auto rr=ex.sum("swig_residual_norms",m,SK_RC_LAMBDA(std::size_t i){return Pair{r[i].a*r[i].a,r[i].b*r[i].b};});
  work.relative_remainder=original.b>0?std::sqrt(rr.b/original.b):0.0;

  // Certification uses the published two ORIGINAL systems on ALL fixed rows.
  // u is recovered from its full row, even when F=0 or is nearly zero.
  // No derivative of sqrt(F) is needed by the original analytic gradient.
  auto certify=[&](){
    ex.each("swig_reconstruct_charges",m,SK_RC_LAMBDA(std::size_t j) {
      const auto s=a[j]; q[j]={s.weight*x[j].a,s.weight*(theta*x[j].a+x[j].b)};
    });
    distribution.measure_operator([&]{
      ex.each("swig_recover_amplitudes",n,SK_RC_LAMBDA(std::size_t i){
        const auto t=f[i]; double off=0;
        for(std::size_t j=0;j<m;++j)if(i!=a[j].original)off+=green(t,a[j])*q[j].a;
        amplitude[i]=((y[i]/ys-off)/t.self)*ys;
        if(dual)adjoint[i]=0.0;
      });ex.fence();});
    ex.each("swig_recover_dual",m,SK_RC_LAMBDA(std::size_t j){if(dual)adjoint[a[j].original]=q[j].b*vs;});
    Pair error{};
    distribution.measure_operator([&]{
      error=ex.sum("swig_full_equation_certificate",n,SK_RC_LAMBDA(std::size_t i){
        const Site t=f[i];
        double v=t.self*(amplitude[i]/ys),z=dual?t.self*(adjoint[i]/vs):0.0;
        for(std::size_t j=0;j<m;++j){
          const Site s=a[j];if(i==s.original)continue;
          const double g=swig_action_coefficient(swig_combined_exponent(t.width,s.width),
              swig_distance(t.x-s.x,t.y-s.y,t.z-s.z),true);
          v+=g*(s.exposure*(amplitude[s.original]/ys));
          if(dual)z+=g*t.exposure*(adjoint[s.original]/vs);
        }
        const double e=y[i]/ys-v,d=dual?t.exposure*(potential[i]/vs)-z:0.0;
        return Pair{e*e,d*d};
      });});
    work.certificate_traversals+=2;
    const Pair rhs=ex.sum("swig_full_rhs",n,SK_RC_LAMBDA(std::size_t i) {
      const double v=y[i]/ys,z=dual?f[i].exposure*(potential[i]/vs):0.0;return Pair{v*v,z*z};
    });
    const double primal=std::sqrt(error.a)/std::max(std::sqrt(rhs.a),1e-14/ys);
    const double secondary=dual?std::sqrt(error.b)/std::max(std::sqrt(rhs.b),1e-14/vs):0.0;
    if(!std::isfinite(primal)||!std::isfinite(secondary))throw std::runtime_error("nonfinite SWIG reciprocal residual");
    return std::max(primal,secondary);
  };
  auto transform=[&](bool first,bool second){
    distribution.measure_operator([&]{
      ex.each("swig_reciprocal_active_pair_action",m,SK_RC_LAMBDA(std::size_t i){
        const Site s=a[i];double v=0,w=0;
        for(std::size_t j=0;j<m;++j)if(j!=i) {
          const double g=green(s,a[j])*a[j].weight;
          if(first)v+=g*p[j].a;
          if(second)w+=g*p[j].b;
        }
        if(first)ap[i].a=p[i].a+s.weight*v;
        if(second)ap[i].b=p[i].b+s.weight*w;
      });ex.fence();});
    ++work.cg_traversals;
  };
  // M^{-1}=I leaves the ordinary paired CG path unchanged. Construct an
  // atom-block inverse only for this explicitly preconditioned request.
  std::unique_ptr<SwigSphereInverse<Pair>> sphere;
  Execution::Array<Pair> Z(ex.device,use_sphere?m:0);
  Pair* direction_residual=use_sphere?Z.ptr():r;
  auto precondition=[&](Pair ordinary) {
    if(!sphere) return ordinary;
    sphere->apply(r,direction_residual);
    return ex.sum("swig_sphere_inner_product",m,SK_RC_LAMBDA(std::size_t i) {
      return Pair{r[i].a*direction_residual[i].a,r[i].b*direction_residual[i].b};
    });
  };
  if(use_sphere) sphere=std::make_unique<SwigSphereInverse<Pair>>(surface,ex.device);
  Pair rho=precondition(rr);
  if(use_sphere)ex.each("swig_sphere_initial_directions",m,SK_RC_LAMBDA(std::size_t i){p[i]=direction_residual[i];});
  double gate=0.25*opt.relative_tolerance;
  double physical=std::numeric_limits<double>::infinity();
  bool first=rr.a>0, second=rr.b>0;
  for(std::size_t step=0;;++step){
    // Each RHS has its own CG polynomial; nearly dependent RHS need no small
    // block inverse. Freeze each once it passes the current transformed gate.
    first=rr.a>gate*gate*original.a;
    second=rr.b>gate*gate*original.b;
    if((!first&&!second)||step==opt.max_iterations) {
      physical=certify();
      if(physical<=opt.relative_tolerance)
        return {work.primal_steps+work.remainder_steps,physical};
      if(step==opt.max_iterations || (rr.a==0 && rr.b==0))break;
      gate=std::min(gate*0.1,0.5*std::max(original.a>0?std::sqrt(rr.a/original.a):0.,
                                           original.b>0?std::sqrt(rr.b/original.b):0.));
      first=rr.a>gate*gate*original.a;second=rr.b>gate*gate*original.b;
    }
    if(!fuse && first && second){transform(true,false);transform(false,true);}
    else transform(first,second);
    const Pair den=ex.sum("swig_pAp",m,SK_RC_LAMBDA(std::size_t i){
      return Pair{first?p[i].a*ap[i].a:0.,second?p[i].b*ap[i].b:0.};});
    if((first&&!(den.a>0))||(second&&!(den.b>0)))throw std::runtime_error("nonpositive reciprocal SWIG CG curvature");
    if((first&&!(rho.a>0))||(second&&!(rho.b>0)))throw std::runtime_error("nonpositive SWIG preconditioned residual");
    const Pair alpha{first?rho.a/den.a:0.,second?rho.b/den.b:0.};
    const Pair next=ex.sum("swig_cg_solution_residual",m,SK_RC_LAMBDA(std::size_t i){
      if(first){x[i].a+=alpha.a*p[i].a;r[i].a-=alpha.a*ap[i].a;}
      if(second){x[i].b+=alpha.b*p[i].b;r[i].b-=alpha.b*ap[i].b;}
      return Pair{r[i].a*r[i].a,r[i].b*r[i].b};});
    if(!std::isfinite(next.a)||!std::isfinite(next.b))throw std::runtime_error("nonfinite reciprocal SWIG CG update");
    const Pair rho_next=precondition(next);
    const Pair beta{first?rho_next.a/rho.a:0.,second?rho_next.b/rho.b:0.};
    ex.each("swig_cg_direction",m,SK_RC_LAMBDA(std::size_t i){
      if(first)p[i].a=direction_residual[i].a+beta.a*p[i].a;
      if(second)p[i].b=direction_residual[i].b+beta.b*p[i].b;
    });
    rr=next;rho=rho_next;work.primal_steps+=first;work.remainder_steps+=second;
  }
  throw std::runtime_error("SWIG reciprocal CG did not converge in the original equations; true relative residual="+std::to_string(physical));
}

#undef SK_RC_LAMBDA
} // namespace libsolvent::detail::reciprocal
