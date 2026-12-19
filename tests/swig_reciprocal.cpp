#include "libsolvent/libsolvent.hpp"
#include "swig_matrix_free.hpp"
#include "continuum_example_molecule.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace libsolvent;
namespace {
void require(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
void compare(const SolvationResult& a,const SolvationResult& b) {
  require(std::abs(a.energy-b.energy)<3e-8,"reciprocal energy mismatch");
  require(a.gradient.size()==b.gradient.size() && a.reaction_potential.size()==b.reaction_potential.size(),"missing response");
  for(std::size_t i=0;i<a.gradient.size();++i)require(norm(a.gradient[i]-b.gradient[i])<8e-8,"reciprocal gradient mismatch");
  for(std::size_t i=0;i<a.reaction_potential.size();++i)require(std::abs(a.reaction_potential[i]-b.reaction_potential[i])<8e-8,"reciprocal potential mismatch");
}
SolvationRequest fixture() {
  SolvationRequest q;
  q.solvent=solvent_parameters("water");
  q.model=ModelKind::IEFPCM;
  q.continuum_cavity=ContinuumCavity::SWIG;
  q.continuum_solver=ContinuumSolver::MatrixFree;
  q.parallel.backend=ParallelBackend::Serial;
  q.derivatives=DerivativeLevel::Gradient;
  q.molecule.atoms={{8,-.65,1.52,{0.,0.,0.}}};
  const auto site=swig_cavity_surface(q).points.front();
  const double t=std::sqrt(302./14.),alpha=.5+(1./28.)/(t+std::sqrt(t*t-1./28.));
  const double width=site.radius/t,inner=site.radius-alpha*width;
  auto second=site.position;
  if(std::abs(site.normal.x)<.65)second.x+=inner+1e-7*width;
  else second.y+=inner+1e-7*width;
  q.molecule.atoms.push_back({8,.47,1.52,second});
  q.reaction_potential_points={{.4,-.3,.7},second};
  return q;
}

void check() {
  auto q=fixture();
  const auto surf=swig_cavity_surface(q);
  double min_positive=1;std::size_t active=0;
  for(const auto& p:surf.points)if(p.exposure>0){min_positive=std::min(min_positive,p.exposure);++active;}
  require(active<surf.points.size() && min_positive>0 && min_positive<1e-17,"test must include zero and tiny positive switching weights");
  std::cout<<"min_positive="<<min_positive<<" active="<<active<<"/"<<surf.points.size()<<"\n";
  for(double eps:{2.,78.3553,1e16})for(auto model:{ModelKind::IEFPCM,ModelKind::COSMO}){
    q.solvent.dielectric=eps;q.model=model;
    q.parallel.backend=ParallelBackend::Serial;
    q.swig.reciprocal_cg=false;q.swig.reference_sphere=false;q.continuum_solver=ContinuumSolver::DenseCollocation;
    auto reference=solve(q);
    q.continuum_solver=ContinuumSolver::MatrixFree;q.swig.reciprocal_cg=true;
    for(auto backend:{ParallelBackend::Serial,ParallelBackend::Kokkos}){
      q.parallel.backend=backend;
      for(bool sphere:{false,true}) {
      q.swig.reference_sphere=sphere;
      auto candidate=solve(q);
      require(candidate.converged && candidate.residual<=q.continuum_iteration.relative_tolerance,"failed original-equation certificate");
      compare(candidate,reference);
      double dg=0,dphi=0;
      for(std::size_t i=0;i<reference.gradient.size();++i)dg=std::max(dg,norm(candidate.gradient[i]-reference.gradient[i]));
      for(std::size_t i=0;i<reference.reaction_potential.size();++i)dphi=std::max(dphi,std::abs(candidate.reaction_potential[i]-reference.reaction_potential[i]));
      std::cout<<"model="<<(model==ModelKind::COSMO?"COSMO":"IEFPCM")<<" eps="<<eps
               <<" space="<<(backend==ParallelBackend::Serial?"direct":Kokkos::DefaultExecutionSpace::name())
               <<" sphere="<<sphere<<" dE="<<std::abs(candidate.energy-reference.energy)
               <<" dG="<<dg<<" dPhi="<<dphi<<" residual="<<candidate.residual<<"\n";
      }
    }
  }
  // One actual forward-coordinate derivative at a moderate dielectric.
  q=fixture();q.swig.reciprocal_cg=true;q.solvent.dielectric=3.;
  const auto analytical=solve(q);
  const double gx=analytical.gradient[0].x,phi=analytical.reaction_potential[1];
  q.derivatives=DerivativeLevel::Energy;q.reaction_potential_points.clear();
  const double h=2e-5;
  q.molecule.atoms[0].position.x+=h;const double e1=solve(q).energy;
  q.molecule.atoms[0].position.x-=2*h;const double e0=solve(q).energy;
  require(std::abs((e1-e0)/(2*h)-gx)<2e-6,"independent energy derivative mismatch");
  q.molecule.atoms[0].position.x+=h;q.molecule.atoms[1].charge+=h;const double eq1=solve(q).energy;
  q.molecule.atoms[1].charge-=2*h;const double eq0=solve(q).energy;
  require(std::abs((eq1-eq0)/(2*h)-phi)<2e-6,"independent charge derivative mismatch");
  q=fixture();q.swig.reciprocal_cg=true;q.model=ModelKind::COSMO;
  q.continuum_iteration.max_iterations=q.continuum_iteration.restart=1;
  bool failed=false;try{(void)solve(q);}catch(const std::runtime_error& e){failed=std::string(e.what()).find("did not converge")!=std::string::npos;}
  require(failed,"one-step nonconvergence not reported");
  for(auto& atom:q.molecule.atoms)atom.charge=0;
  auto zero=solve(q);require(zero.energy==0 && zero.residual==0,"zero-source system");
}

}
int main() try {
    auto q=fixture();q.swig.reciprocal_cg=true;q.swig.reference_sphere=true;
    const auto serial=solve(q);
    require(serial.converged && !Kokkos::is_initialized(),"standalone weighted CPU solve took runtime ownership");
    Kokkos::ScopeGuard guard;check();return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
