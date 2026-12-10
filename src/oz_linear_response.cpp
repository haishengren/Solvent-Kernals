#include <SolventKernals/OzLinearResponse.hpp>
#include "rism_oz_mixing.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace SolventKernals::research {
namespace tangent {
using namespace libsolvent;
using Policy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,Kokkos::IndexType<std::size_t>>;
constexpr double kB=8.617333262145e-5, ke=14.3996454784255;
// Evaluate on the host at compile time; nvcc cannot call the std function
// from a KOKKOS_INLINE_FUNCTION in a CUDA 12 build.
constexpr double undefined_derivative=std::numeric_limits<double>::quiet_NaN();

// Serial means ordinary host storage, including when Kokkos is not initialized.
// Kokkos work buffers and the FFT workspace use the same execution space.
template<class T> struct Buffer {
  std::vector<T> host;
  Kokkos::View<T*> dev;
  Buffer()=default;
  Buffer(bool device,std::size_t n) {
    if(device) dev=Kokkos::View<T*>("oz_tangent_scratch",n);
    else host.resize(n);
  }
  T* data() {return dev.data()?dev.data():host.data();}
  void assign(bool device,const std::vector<T>& input) {
    if(!device) {host=input;return;}
    dev=Kokkos::View<T*>("oz_tangent_field",input.size());
    if(input.empty())return;
    auto mirror=Kokkos::create_mirror_view(dev);
    std::copy(input.begin(),input.end(),mirror.data());
    Kokkos::deep_copy(dev,mirror);
  }
};
struct Execution {
  bool device{};
  template<class F> void each(const char* label,std::size_t n,F f) const {
    if(device) Kokkos::parallel_for(label,Policy(0,n),f);
    else for(std::size_t i=0;i<n;++i) f(i);
  }
  template<class F> double sum(const char* label,std::size_t n,F f) const {
    double value=0.;
    if(device)
      Kokkos::parallel_reduce(label,Policy(0,n),
        KOKKOS_LAMBDA(std::size_t i,double& s){s+=f(i);},value);
    else for(std::size_t i=0;i<n;++i)value+=f(i);
    return value;
  }
  template<class F> Vec3 vector_sum(std::size_t n,F f) const {
    double x=0.,y=0.,z=0.;
    if(device)
      Kokkos::parallel_reduce("oz_tangent_force",Policy(0,n),
        KOKKOS_LAMBDA(std::size_t i,double& a,double& b,double& c){
          const auto v=f(i); a+=v.x;b+=v.y;c+=v.z;},
        Kokkos::Sum<double>(x),Kokkos::Sum<double>(y),Kokkos::Sum<double>(z));
    else for(std::size_t i=0;i<n;++i){const auto v=f(i); x+=v.x;y+=v.y;z+=v.z;}
    return {x,y,z};
  }
  double dot(std::size_t n,const double* a,const double* b) const {
    return sum("oz_tangent_dot",n,KOKKOS_LAMBDA(std::size_t i){return a[i]*b[i];});
  }
};
struct AtomData { Vec3 r; double q,sigma,sqrt_eps; };
struct Site {double q,sigma,sqrt_eps,sqrt_rho;};
struct Radial { Vec3 d; double force, curvature; };
struct Grid {
  Vec3 center;
  double spacing,shift,floor;
  std::size_t n,cells;
  KOKKOS_INLINE_FUNCTION Radial pair(std::size_t k,AtomData a,Site s) const {
    Vec3 d{double(k%n)*spacing-shift+center.x-a.r.x,
           double((k/n)%n)*spacing-shift+center.y-a.r.y,
           double(k/(n*n))*spacing-shift+center.z-a.r.z};
    const double r2=d.x*d.x+d.y*d.y+d.z*d.z;
    const double r=Kokkos::sqrt(r2);
    const double coul=ke*a.q*s.q, eps=a.sqrt_eps*s.sqrt_eps;
    if(r==floor && (coul!=0. || eps!=0.)) {
      // The clamped potential has a kink here; it has no Cartesian Hessian.
      return {d,undefined_derivative,undefined_derivative};
    }
    if(r<floor)return {d,0.,0.};
    const double inv2=1./r2;
    double f=coul*inv2/r, curvature=3.*f*inv2;
    if(eps!=0.) {
      const double ratio=(.5*a.sigma+.5*s.sigma)/r;
      const double t=ratio*ratio, six=t*t*t;
      f+=24.*eps*six*(2.*six-1.)*inv2;
      curvature+=24.*eps*six*(28.*six-8.)*inv2*inv2;
    }
    return {d,f,curvature};
  }
};
struct ClosureData {double slope, g, w;};

struct Solver {
  SolvationResult base;
  std::unique_ptr<detail::OzCorrelationWorkspace> workspace;
  Execution ex;
  Grid grid;
  std::size_t n{}, m{}, atoms{};
  double beta{}, volume{}, wmax{};
  RismIterationOptions mix_options;
  double mixing{};
  Buffer<AtomData> atom_table;
  Buffer<Site> site_table;
  Buffer<ClosureData> closure;
  Buffer<std::size_t> indices;
  explicit Solver(const SolvationRequest& request) {
    if(request.model!=ModelKind::RISM3D || request.rism_equation!=RismEquation::OrnsteinZernike)
      throw std::invalid_argument("OzLinearResponse requires a 3D-RISM OZ model");
    // The neutral split is an algebraic decomposition, but the ionic
    // reciprocal correction adds a geometry-dependent affine field.
    if(request.rism_long_range_treatment!=RismLongRangeTreatment::Disabled)
      throw std::invalid_argument("OzLinearResponse currently requires the unsplit finite-box OZ response");
    SolvationRequest q=request; q.derivatives=DerivativeLevel::Gradient;
    workspace=detail::prepare_oz_linear_response(q,base);
    ex.device=use_kokkos(q.parallel);
    mix_options=q.rism_iteration;mixing=q.rism_mixing;
    atoms=q.molecule.atoms.size(); n=base.solvent_density.size();
    const auto ng=base.global_grid_points;
    grid={q.rism_grid_center,q.grid_spacing,.5*double(ng-1)*q.grid_spacing,
          q.rism_minimum_distance,ng,ng*ng*ng};
    beta=1./(kB*q.solvent.temperature);volume=std::pow(q.grid_spacing,3);
    std::vector<AtomData> ad;
    for(const auto& a:q.molecule.atoms) {
      double charge=!q.electrostatic_sources.empty()?0.:
          (!q.electron_density.empty()?double(a.atomic_number):a.charge);
      ad.push_back({a.position,charge,a.rism_lj_sigma,std::sqrt(a.rism_lj_epsilon)});
    }
    std::vector<Site> sd;
    for(const auto& s:q.solvent.rism_sites)sd.push_back({s.charge,s.lj_sigma,
        std::sqrt(s.lj_epsilon),std::sqrt(s.bulk_density)});
    std::vector<ClosureData> cd(n);
    std::vector<std::size_t> active;
    for(std::size_t i=0;i<n;++i) {
      const double g=base.solvent_density[i]/q.solvent.rism_sites[i/grid.cells].bulk_density;
      const double a=q.rism_closure==RismClosure::KH ? std::min(g,1.) : g;
      const double w=std::sqrt(std::abs(1.-a));
      cd[i]={a,g,w};
      if(w!=0.)active.push_back(i);
      wmax=std::max(wmax,w);
    }
    m=active.size();
    atom_table.assign(ex.device,ad);site_table.assign(ex.device,sd);
    closure.assign(ex.device,cd);indices.assign(ex.device,active);
  }

  OzTangentResult apply(const std::vector<Vec3>& direction,OzTangentOptions opt) {
    if(direction.size()!=atoms || !std::isfinite(opt.relative_tolerance) ||
       !(opt.relative_tolerance>0. && opt.relative_tolerance<1.) || !opt.max_iterations)
      throw std::invalid_argument("invalid OZ tangent direction length or solve options");
    if(opt.solver!=OzTangentSolver::SignedMINRES && opt.solver!=OzTangentSolver::DirectDIIS)
      throw std::invalid_argument("unknown OZ tangent solver");
    double direction_scale=0.;
    for(const auto& v:direction) {
      if(!std::isfinite(v.x)||!std::isfinite(v.y)||!std::isfinite(v.z))
        throw std::invalid_argument("OZ tangent direction must be finite");
      direction_scale=std::max({direction_scale,std::abs(v.x),std::abs(v.y),std::abs(v.z)});
    }
    if(direction_scale==0.) {
      OzTangentResult zero;zero.hessian_vector.resize(atoms);return zero;
    }
    auto unit=direction;
    for(auto& v:unit) {v.x/=direction_scale;v.y/=direction_scale;v.z/=direction_scale;}
    Buffer<Vec3> dirs;dirs.assign(ex.device,unit);
    const auto* vdir=dirs.data(); const auto* A=atom_table.data();
    const auto* S=site_table.data(); const auto* C=closure.data(); const auto* I=indices.data();
    const auto gr=grid;const auto na=atoms;const double kt_inv=beta;
    const auto cells=gr.cells;
    Buffer<double> direct0(ex.device,n),chi_in(ex.device,n),chi_out(ex.device,n),
                   density_delta(ex.device,n);
    auto q=direct0.data(), in=chi_in.data(), out=chi_out.data(), dg=density_delta.data();
    // Seed dc0 = f' * db. Strong repulsive cores have f'=0 rather than a
    // large bare field which must be cancelled by the Krylov solution.
    ex.each("oz_tangent_source",n,KOKKOS_LAMBDA(std::size_t i){
      const auto s=S[i/cells];double u=0.;
      for(std::size_t j=0;j<na;++j) {
        const auto p=gr.pair(i%cells,A[j],s);const auto v=vdir[j];
        u+=p.force*(p.d.x*v.x+p.d.y*v.y+p.d.z*v.z);
      }
      in[i]=q[i]=-kt_inv*C[i].slope*u;
    });
    const double denom2=ex.sum("oz_tangent_rhs_norm",n,KOKKOS_LAMBDA(std::size_t i){
      const double z=S[i/cells].sqrt_rho*q[i];return z*z;});
    if(!std::isfinite(denom2))throw std::runtime_error("undefined OZ potential derivative (distance floor or overflow)");
    OzTangentResult res;
    auto chi=[&]{workspace->apply_chi(in,out);++res.response_applications;};
    if(denom2==0.) {
      ex.each("oz_tangent_no_density_response",n,KOKKOS_LAMBDA(std::size_t i){dg[i]=0.;});
    } else {
      chi();
      // Check the *original*, unprojected derivative of h=f(b+h-c).
      auto check=[&] {
        const double err=ex.sum("oz_tangent_true_residual",n,KOKKOS_LAMBDA(std::size_t i){
          dg[i]=q[i]+C[i].slope*(out[i]-in[i]);
          const double z=S[i/cells].sqrt_rho*(out[i]-dg[i]);return z*z;});
        res.relative_residual=std::sqrt(err/denom2);
        if(!std::isfinite(res.relative_residual))throw std::runtime_error("nonfinite OZ tangent defect");
        return res.relative_residual<=opt.relative_tolerance;
      };
      bool done=check();
      if(!done && opt.solver==OzTangentSolver::DirectDIIS) {
        // Reference implementation of the unsymmetrized equations using the
        // same DIIS history and mixing controls as the base solver. No
        // signed contrast or reciprocal reduction is used.
        SolvationRequest mix_request;mix_request.rism_iteration=mix_options;
        mix_request.rism_iteration.acceleration=RismAcceleration::DIIS;
        mix_request.rism_mixing=mixing;
        std::unique_ptr<detail::OzCpuMixing> host_mix;
        detail::OzDeviceMixing device_mix;
        if(ex.device) device_mix.initialize(mix_request,n,false);
        else host_mix=std::make_unique<detail::OzCpuMixing>(mix_request,n);
        Buffer<double> defect(ex.device,n);auto* z=defect.data();
        while(!done && res.iterations<opt.max_iterations) {
          ex.each("oz_tangent_direct_residual",n,KOKKOS_LAMBDA(std::size_t i){z[i]=dg[i]-out[i];});
          const double norm=std::sqrt(denom2)*res.relative_residual;
          if(ex.device) device_mix.step(chi_in.dev,defect.dev,norm);
          else host_mix->step(chi_in.host,defect.host,norm);
          ++res.iterations;chi();done=check();
        }
        if(!done)throw std::runtime_error("OZ tangent DIIS did not meet its physical residual tolerance");
      }
      if(!done) {
        // All Krylov vectors live only on the active set; χ still acts on the full grid.
        Buffer<double> sol(ex.device,m), rprev(ex.device,m),rcur(ex.device,m),ar(ex.device,m),
                       vn(ex.device,m),wlast(ex.device,m),wprev(ex.device,m);
        auto x=sol.data(), old=rprev.data(), r=rcur.data(), y=ar.data(), v=vn.data(),
             w1=wlast.data(), w2=wprev.data();
          ex.each("oz_tangent_reduced_rhs",m,KOKKOS_LAMBDA(std::size_t j){
            const auto i=I[j];r[j]=-C[i].w*S[i/cells].sqrt_rho*(out[i]-q[i]);
          });

        // Paige--Saunders MINRES, not CG: HNC can have f'>1 and the sign
        // matrix can be indefinite. Maintain three Lanczos and two update vectors.
        double b=std::sqrt(ex.dot(m,r,r)),prevb=1.,cs=-1.,sn=0.,dbar=0.,epsln=0.,phibar=b;
        bool ok=false;
        for(std::size_t k=0;k<opt.max_iterations && b>0.;++k){
          ex.each("oz_tangent_clear_fft_input",n,KOKKOS_LAMBDA(std::size_t i){in[i]=0.;});
          ex.each("oz_tangent_scatter",m,KOKKOS_LAMBDA(std::size_t j){
            const auto i=I[j];v[j]=r[j]/b;in[i]=C[i].w*v[j]/S[i/cells].sqrt_rho;
          });
          chi();
          const double prevcoef=k?b/prevb:0.;
          const double alpha=ex.sum("oz_tangent_lanczos_alpha",m,KOKKOS_LAMBDA(std::size_t j){
            const auto i=I[j];const auto c=C[i];
            y[j]=(c.slope>1.?-c.slope:c.slope)*v[j]+c.w*S[i/cells].sqrt_rho*out[i]-prevcoef*old[j];
            return v[j]*y[j];
          });
          const double nextb=std::sqrt(ex.sum("oz_tangent_lanczos_beta",m,KOKKOS_LAMBDA(std::size_t j){
            y[j]-=alpha*v[j];return y[j]*y[j];}));
          const double oldeps=epsln,delta=cs*dbar+sn*alpha,gbar=sn*dbar-cs*alpha;
          epsln=sn*nextb;dbar=-cs*nextb;
          const double gamma=std::hypot(gbar,nextb);
          if(!(gamma>0.) || !std::isfinite(gamma))break;
          cs=gbar/gamma;sn=nextb/gamma;
          const double phi=cs*phibar;phibar*=sn;
          ex.each("oz_tangent_minres_update",m,KOKKOS_LAMBDA(std::size_t j){
            w2[j]=(v[j]-oldeps*w2[j]-delta*w1[j])/gamma;x[j]+=phi*w2[j];
          });
          std::swap(w1,w2);std::swap(old,r);std::swap(r,y);prevb=b;b=nextb;
          res.iterations=k+1;
          if(wmax*std::abs(phibar)<=std::sqrt(denom2)*opt.relative_tolerance ||
             b==0. || res.iterations==opt.max_iterations){
            ex.each("oz_tangent_restore_unit_slope",n,KOKKOS_LAMBDA(std::size_t i){in[i]=q[i];});
            ex.each("oz_tangent_restore_active",m,KOKKOS_LAMBDA(std::size_t j){
              const auto i=I[j];in[i]+=C[i].w*x[j]/S[i/cells].sqrt_rho;
            });
            chi();
            if(check()){ok=true;break;}
          }
        }
        if(!ok)throw std::runtime_error("OZ tangent MINRES did not meet its physical residual tolerance");
      }
    }
    // Analytic directional derivative of the original force. Use the closure
    // dg, not a tiny OZ residual amplified by a large core potential derivative.
    res.hessian_vector.resize(atoms);
    const double dv=volume;
    for(std::size_t j=0;j<atoms;++j){
      const auto atom=A; // table belongs to the active execution space
      res.hessian_vector[j]=ex.vector_sum(n,KOKKOS_LAMBDA(std::size_t i){
        const auto s=S[i/cells];const auto p=gr.pair(i%cells,atom[j],s); const auto t=vdir[j];
        const auto d=p.d;const double proj=d.x*t.x+d.y*t.y+d.z*t.z;
        const double weight=dv*s.sqrt_rho*s.sqrt_rho;
        const double first=weight*(dg[i]*p.force+C[i].g*p.curvature*proj);
        const double second=-weight*C[i].g*p.force;
        return Vec3{first*d.x+second*t.x,first*d.y+second*t.y,first*d.z+second*t.z};
      });
      auto& hv=res.hessian_vector[j];hv=hv*direction_scale;
      if(!std::isfinite(hv.x)||!std::isfinite(hv.y)||!std::isfinite(hv.z))
        throw std::runtime_error("OZ tangent force is undefined at the clamped distance or overflowed");
    }
    return res;
  }
};
} // namespace tangent

struct OzLinearResponse::Impl : tangent::Solver { using Solver::Solver; };
OzLinearResponse::OzLinearResponse(const libsolvent::SolvationRequest& q)
  : impl_(std::make_unique<Impl>(q)) {}
OzLinearResponse::~OzLinearResponse()=default;
OzLinearResponse::OzLinearResponse(OzLinearResponse&&) noexcept=default;
OzLinearResponse& OzLinearResponse::operator=(OzLinearResponse&&) noexcept=default;
const libsolvent::SolvationResult& OzLinearResponse::base() const{return impl_->base;}
std::size_t OzLinearResponse::responsive_cells() const{return impl_->m;}
OzTangentResult OzLinearResponse::apply(const std::vector<libsolvent::Vec3>& v,
                                        OzTangentOptions o){return impl_->apply(v,o);}
}
