#include <SolventKernals/CosmoEnergyBound.hpp>
#include "libsolvent/libsolvent.hpp"
#include "continuum_example_molecule.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace libsolvent;
using namespace SolventKernals::research;
namespace {
void demand(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
SolvationRequest water(std::size_t n) {
  SolvationRequest r;
  r.model=ModelKind::COSMO;r.continuum_cavity=ContinuumCavity::SWIG;
  r.continuum_solver=ContinuumSolver::MatrixFree;r.parallel.backend=ParallelBackend::Serial;
  r.solvent=solvent_parameters("water");r.molecule=examples::water_cluster(n);
  r.derivatives=DerivativeLevel::Energy;return r;
}
SolvationRequest tiny() {
  auto r=water(1);r.molecule.atoms={{8,-.7,1.52,{0,0,0}}};
  const auto p=swig_cavity_surface(r).points[0];auto center=p.position;
  const double t=std::sqrt(302./14.),a=.5+(1./28.)/(t+std::sqrt(t*t-1./28.));
  const double dist=p.radius+(1.e-7-a)*p.radius/t;
  if(std::abs(p.normal.x)<.6)center.x+=dist;else center.y+=dist;
  r.molecule.atoms.push_back({8,.3,1.52,center});return r;
}
void cholesky_check(const SolvationRequest& q,double mu) {
  // Independent dense test of the claimed lower eigenvalue: all pivots of
  // A-mu I must stay positive. No eigensolve or factorization in the algorithm.
  auto surf=swig_cavity_surface(q);std::vector<SwigSurfacePoint> a;
  for(const auto& p:surf.points)if(p.exposure>0)a.push_back(p);
  std::size_t n=a.size();std::vector<double> c(n*n),l(n);
  for(std::size_t i=0;i<n;++i)l[i]=std::sqrt(a[i].exposure/(a[i].gaussian_exponent*std::sqrt(2./std::acos(-1.))));
  for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<=i;++j){
    double x=i==j?1.-mu:l[i]*l[j]*gaussian_coulomb_kernel(
      combined_gaussian_exponent(a[i].gaussian_exponent,a[j].gaussian_exponent),
      norm(a[i].position-a[j].position)).potential;
    for(std::size_t k=0;k<j;++k)x-=c[i*n+k]*c[j*n+k];
    if(i==j){demand(x>0,"claimed spectral floor exceeds a dense Cholesky pivot");c[i*n+i]=std::sqrt(x);}
    else c[i*n+j]=x/c[j*n+j];
  }
}
void check() {
  auto hard=tiny();const auto surface=swig_cavity_surface(hard);
  bool buried=false,small=false;
  for(const auto& p:surface.points){buried|=p.exposure==0;small|=p.exposure>0&&p.exposure<1e-17;}
  demand(buried&&small,"missing extreme exposures in test");
  for(auto q:{water(1),hard}){
    q.continuum_solver=ContinuumSolver::DenseCollocation;
    const double ref=solve(q).energy;q.continuum_solver=ContinuumSolver::MatrixFree;
    auto strict=q;strict.swig.reciprocal_cg=true;const auto rr=solve(strict);
    for(auto backend:{ParallelBackend::Serial,ParallelBackend::Kokkos}){
      q.parallel.backend=backend;std::size_t last=0;
      for(double width:{1e-3,1e-5,1e-8,1e-10}){
        CosmoBoundOptions o;o.target_width_eV=width;
        const auto r=cosmo_energy_bound(q,o);
        demand(r.status==CosmoBoundStatus::TargetReached && r.window.has_value() && r.spectral_floor>0,"missing usable energy window");
        const auto w=*r.window;
        demand(w.width_eV<=width && w.lower_eV<=ref+2e-13 && w.upper_eV>=ref-2e-13,"dense energy is outside the reported window");
        demand(r.iterations>=last,"tighter target used fewer deterministic CG steps");last=r.iterations;
        if(width==1e-3){demand(r.iterations<rr.iterations,"energy tolerance did not permit early stop");if(backend==ParallelBackend::Serial)cholesky_check(q,r.spectral_floor);}
        std::cout<<std::setprecision(15)<<"ref="<<ref<<" lower="<<w.lower_eV<<" upper="<<w.upper_eV<<" mu="<<r.spectral_floor
                 <<" steps="<<r.iterations<<" strict_steps="<<rr.iterations<<" residual="<<r.normalized_residual<<'\n';
      }
    }
  }
  auto q=water(1);CosmoBoundOptions o;o.max_iterations=0;
  const auto wide=cosmo_energy_bound(q,o);
  demand(wide.status==CosmoBoundStatus::IterationLimit && wide.window && wide.iterations==0 && wide.window->upper_eV==0,"initial variational trial");
  o.overlap_scale=16.;
  const auto failed=cosmo_energy_bound(q,o);
  demand(failed.status==CosmoBoundStatus::NoPositiveMinorant && !failed.window && failed.spectral_floor<=0,"nonpositive minorant must refuse an interval");
  for(auto& a:q.molecule.atoms)a.charge=0;
  const auto zero=cosmo_energy_bound(q);
  demand(zero.status==CosmoBoundStatus::TargetReached && zero.window->width_eV==0,"neutral zero source");
}
}
int main() try {
   const auto serial=cosmo_energy_bound(water(1));
   demand(serial.status==CosmoBoundStatus::TargetReached && !Kokkos::is_initialized(),"standalone COSMO budget requires a runtime");
   Kokkos::ScopeGuard guard;check();return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
