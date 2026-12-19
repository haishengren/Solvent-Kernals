#include <SolventKernals/OzLinearResponse.hpp>
#include <libsolvent/model.hpp>
#include <libsolvent/rism_io.hpp>
#include <libsolvent/solvent.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
using namespace libsolvent;
using SolventKernals::research::OzLinearResponse;
using SolventKernals::research::OzTangentOptions;
using SolventKernals::research::OzTangentSolver;

namespace {
using V=std::vector<Vec3>;
void check(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
double at(const Vec3& v,std::size_t j){return j==0?v.x:(j==1?v.y:v.z);}
double maxdiff(const V& a,const V& b) {
  check(a.size()==b.size(),"vector shape");
  double e=0.;for(std::size_t i=0;i<a.size();++i)for(int k=0;k<3;++k)
    e=std::max(e,std::abs(at(a[i],k)-at(b[i],k)));
  return e;
}
double scalar(const V& a,const V& b) {
  double z=0.;for(std::size_t i=0;i<a.size();++i)z+=dot(a[i],b[i]);return z;
}
V fd(SolvationRequest q,const V& v,double step,std::size_t& iterations,double* max_residual=nullptr) {
  auto p=q;
  for(std::size_t j=0;j<v.size();++j){
    p.molecule.atoms[j].position+=v[j]*step;
    q.molecule.atoms[j].position+=v[j]*(-step);
  }
  p.derivatives=q.derivatives=DerivativeLevel::Gradient;
  auto a=solve(p),b=solve(q);iterations+=a.iterations+b.iterations;
  if(max_residual)*max_residual=std::max(a.residual,b.residual);
  V result(v.size());for(std::size_t i=0;i<v.size();++i)result[i]=(a.gradient[i]-b.gradient[i])*(.5/step);
  return result;
}
SolvationRequest fixture(RismClosure closure, ParallelBackend backend) {
  SolvationRequest q;q.model=ModelKind::RISM3D;q.derivatives=DerivativeLevel::Gradient;
  q.grid_points=6;q.grid_spacing=.9;q.rism_grid_center={.3,-.2,.25};
  q.molecule.atoms={{1,.003,1.,{-.42,.18,-.13},.75,.00035},
                    {1,-.003,1.,{.63,-.27,.41},.68,.00022}};
  q.solvent.rism_sites={{"A",.12,.025,1,.83,.00025},{"B",-.12,.05,1,.77,.00031}};
  const auto m=q.grid_points*q.grid_points*q.grid_points;
  auto& h=q.solvent.rism_bulk_susceptibility;h.assign(4*m,0);
  h[0]=.83;h[3*m]=.91;h[m+1]=.12;h[2*m+q.grid_points-1]=.06;
  q.rism_closure=closure;q.parallel.backend=backend;q.rism_mixing=.7;
  q.rism_iteration.acceleration=RismAcceleration::DIIS;
  q.max_iterations=3000;q.convergence_threshold=1e-13;return q;
}
V v{{.53,-.38,.26},{-.21,.42,.17}}, w{{-.29,.11,.36},{.39,-.33,.22}};
void regress(RismClosure cl,ParallelBackend backend) {
  auto q=fixture(cl,backend);
  OzLinearResponse plan(q);
  const auto hv=plan.apply(v),hw=plan.apply(w);
  check(plan.base().iterations>0 && plan.responsive_cells()>0 && hv.iterations>0 &&
        hv.relative_residual<=1e-10 && hv.response_applications>=hv.iterations,"MINRES response not exercised");
  const auto standard=plan.apply(v,{1e-10,500,OzTangentSolver::DirectDIIS});
  check(standard.relative_residual<=1e-10 && maxdiff(standard.hessian_vector,hv.hessian_vector)<1e-10,
        "full-space DIIS and signed MINRES disagree");
  const auto& b=plan.base();
  bool linear=false,enhanced=false,depleted=false;
  for(std::size_t i=0;i<b.solvent_density.size();++i){
    const double g=b.solvent_density[i]/q.solvent.rism_sites[i/(6*6*6)].bulk_density;
    enhanced|=g>1.0001;depleted|=g<.99;linear|=g>=1.;
  }
  check(enhanced && depleted && linear, "test missed a closure branch");
  if(cl==RismClosure::KH)check(plan.responsive_cells()<b.solvent_density.size(),"KH exact elimination absent");
  check(std::abs(scalar(w,hv.hessian_vector)-scalar(v,hw.hessian_vector))<4e-11,"Hessian bilinear reciprocity");
  V mixed=v;for(std::size_t i=0;i<v.size();++i)mixed[i]+=w[i]*.37;
  auto comb=hv.hessian_vector;for(std::size_t i=0;i<v.size();++i)comb[i]+=hw.hessian_vector[i]*.37;
  check(maxdiff(plan.apply(mixed).hessian_vector,comb)<2e-11,"Hessian action not linear");
  std::size_t nonlinear=0;
  const auto coarse=fd(q,v,.002,nonlinear),fine=fd(q,v,.0005,nonlinear),tight=fd(q,v,.000125,nonlinear);
  const double e0=maxdiff(hv.hessian_vector,coarse),e1=maxdiff(hv.hessian_vector,fine),e2=maxdiff(hv.hessian_vector,tight);
  std::cout<<"closure="<<(cl==RismClosure::KH?"KH":"HNC")<<" backend="<<(backend==ParallelBackend::Serial?"direct":"Kokkos")
    <<" cells="<<plan.responsive_cells()<<" steps="<<hv.iterations<<" defect="<<hv.relative_residual
    <<" FD-errors="<<e0<<","<<e1<<","<<e2<<" bilinear-difference="<<std::abs(scalar(w,hv.hessian_vector)-scalar(v,hw.hessian_vector))<<"\n";
  check(e1<.13*e0 && e2<.16*e1 && e2<2e-7,"central difference did not converge to implicit Hessian action");
  // Independent scalar check: curvature of the original free energy, not its
  // exported force or a two-vector symmetry test. Neither energy solve sees a tangent.
  auto p=q, minus=q;
  constexpr double h=4e-4;
  for(std::size_t j=0;j<v.size();++j) {
    p.molecule.atoms[j].position+=v[j]*h;minus.molecule.atoms[j].position+=v[j]*(-h);
  }
  p.derivatives=minus.derivatives=DerivativeLevel::Energy;
  const double energy_curvature=((solve(p).energy-b.energy)+(solve(minus).energy-b.energy))/(h*h);
  check(std::abs(energy_curvature-scalar(v,hv.hessian_vector))<3e-7,"energy directional curvature");
  auto looser=q;looser.convergence_threshold=1e-10;
  check(maxdiff(OzLinearResponse(looser).apply(v).hessian_vector,hv.hessian_vector)<2e-8,
        "sensitivity to nonlinear base tolerance");
  const auto z=plan.apply(V(v.size()));check(z.iterations==0 && z.response_applications==0 && maxdiff(z.hessian_vector,V(v.size()))==0.,"zero direction");
  bool bad=false;try{plan.apply(v,{1e-14,1});}catch(const std::runtime_error&){bad=true;}
  check(bad,"iteration limit silently returned result");
}
void cutoff_edge(ParallelBackend backend) {
  // Clamp has no Hessian when a coupled grid point lies on its boundary.
  auto kink=fixture(RismClosure::KH,backend);
  kink.rism_grid_center={0.,0.,0.};kink.grid_spacing=1.;kink.rism_minimum_distance=.5;
  kink.molecule.atoms[0].position={0.,.5,.5};
  OzLinearResponse kink_plan(kink); // the energy and base force are defined by the clamp convention
  bool undefined=false;try{kink_plan.apply(v);}catch(const std::runtime_error& e) {
    undefined=std::string(e.what()).find("distance floor")!=std::string::npos;
  }
  check(undefined,"cutoff kink silently differentiated");
}

void edge_cases() {
  auto q=fixture(RismClosure::KH,ParallelBackend::Serial);
  q.solvent.rism_sites={{"negative",-.2,.03,1,0.,0.}};
  q.molecule.atoms={{1,.02,1.,{.17,.13,-.09},0.,0.}};
  const std::size_t cells=q.grid_points*q.grid_points*q.grid_points;
  q.solvent.rism_bulk_susceptibility.assign(cells,0.);
  q.solvent.rism_bulk_susceptibility[0]=1.;
  // chi=I and purely attractive KH potential: all rows are exactly linear.
  OzLinearResponse flat(q);const V one{{.3,-.15,.2}};
  auto y=flat.apply(one);
  std::size_t it=0;
  check(flat.responsive_cells()==0 && y.iterations==0 && y.response_applications==1 &&
        maxdiff(y.hessian_vector,fd(q,one,1e-4,it))<1e-8,"unit-slope elimination");
  // Explicit ESP sites are fixed: moving a charge-free LJ-disabled atom has no effect.
  q.electrostatic_sources={{{-.3,.4,.1},.01}};
  auto static_result=OzLinearResponse(q).apply(one);
  check(static_result.response_applications==0 && maxdiff(static_result.hessian_vector,V(1))==0.,
        "auxiliary electrostatic charge followed the nuclei");
  // A fixed total solute charge makes an enabled nonzero k=0 correction
  // constant under coordinate derivatives. Keep it in the base, not in χ v.
  q=fixture(RismClosure::KH,ParallelBackend::Serial);
  q.molecule.atoms[1].charge=.002;
  q.rism_apply_xvv_k0_correction=true;q.solvent.rism_background_correction={.23,-.41};
  OzLinearResponse uniform(q);auto hz=uniform.apply(v);
  auto nf=q;nf.rism_apply_xvv_k0_correction=false;
  check(std::abs(uniform.base().energy-OzLinearResponse(nf).base().energy)>1e-10 &&
        maxdiff(hz.hessian_vector,fd(q,v,.000125,it))<1e-7, "uniform k=0 derivative included incorrectly");
  q.rism_long_range_treatment=RismLongRangeTreatment::NeutralSolvent;
  bool bad=false;try{OzLinearResponse unsupported(q);}catch(const std::invalid_argument&){bad=true;}
  check(bad,"unsupported long-range split accepted");
}

}
int main(int argc, char** argv) try {
  edge_cases(); // standalone serial solve, no Kokkos initialization
  cutoff_edge(ParallelBackend::Serial);
  Kokkos::ScopeGuard guard(argc,argv);
  cutoff_edge(ParallelBackend::Kokkos);
  for(auto backend:{ParallelBackend::Serial,ParallelBackend::Kokkos})
    for(auto closure:{RismClosure::KH,RismClosure::HNC})regress(closure,backend);
  return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
