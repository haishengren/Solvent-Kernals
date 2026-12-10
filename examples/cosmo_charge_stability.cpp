// One fixed Gaussian COSMO cavity, two internal charge sites, one transfer x.
// The independent dense solves at the end are for validation, not decisions.
#include <SolventKernals/CosmoChargeEquilibrium.hpp>
#include <SolventKernals/SolventKernals.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace sk = SolventKernals;
namespace research = sk::research;
using Status = research::CosmoEquilibriumStatus;
struct Interval { double lo,hi; };
Interval critical_hardness(const research::CosmoResponseFamily& f) {
  // Source coefficients are (1,x). q^T U q includes the solvent's factor 1/2.
  const double lo=-2*f.upper_matrix_eV.at(3);
  return {lo,lo+2*f.width_matrix_eV.at(3)};
}
const char* name(Status s) {
  switch(s) {
    case Status::Stable:return "stable";
    case Status::NegativeCurvature:return "negative curvature";
    case Status::Inconclusive:return "inconclusive";
  }
  throw std::logic_error("invalid equilibrium status");
}
int main() try {
  sk::SolvationRequest r;
  r.model=sk::ModelKind::COSMO;
  r.continuum_cavity=sk::ContinuumCavity::SWIG;
  r.continuum_solver=sk::ContinuumSolver::MatrixFree;
  r.parallel.backend=sk::ParallelBackend::Serial;
  r.solvent=sk::solvent_parameters("water");
  r.molecule.atoms={{6,0.,1.8,{0,0,0}}};
  r.derivatives=sk::DerivativeLevel::Energy;
  const research::CosmoSourceModes modes{
    {{.21,.1,.05},{.91,-.15,.21}},2,{.8,1., .2,-1.}
  }; // charges are 0.8+x and 0.2-x; their sum is always +1 e

  research::CosmoFamilyOptions coarse;
  coarse.target_width_eV=1.e-9;coarse.max_rank=4;
  const auto initial=research::build_cosmo_response_family(r,modes,coarse);
  if(initial.status==research::CosmoFamilyStatus::NoPositiveMinorant)
    throw std::runtime_error("no spectral floor for this cavity");
  const auto c=critical_hardness(initial);
  // Chosen from the COARSE interval alone, not fitted to the dense solution.
  const double cases[]={.5*c.lo, c.lo+.5*(c.hi-c.lo), c.hi+.5*(c.hi-c.lo)};
  std::cout<<std::fixed<<std::setprecision(10)
           <<"charge transfer x (e): (0.8+x, 0.2-x); gas energy = 3.25 - 0.11384 x + J x^2/2 (eV)\n"
           <<"coarse J_c (eV/e^2), rank "<<initial.rank<<": ["<<c.lo<<", "<<c.hi<<"]\n";
  // A model electronegativity close to the solvent field keeps the charge
  // finite near the curvature crossing. These are illustrative parameters.
  research::QuadraticChargeHost host{3.25,{-.11384},{0.}};
  const Status expected[]={Status::NegativeCurvature,Status::Inconclusive,Status::Stable};
  for(int i=0;i<3;++i) {
    host.hessian_eV={cases[i]};
    const auto result=research::equilibrate_cosmo_charges(initial,host);
    std::cout<<"J="<<cases[i]<<" -> "<<name(result.status)<<'\n';
    if(result.status!=expected[i])throw std::runtime_error("coarse decision disagrees with curvature window");
  }

  // Refine the solvent response, not the gas hardness or the cavity.
  research::CosmoFamilyOptions tight;tight.target_width_eV=1.e-9;
  const auto refined=research::build_cosmo_response_family(r,modes,tight);
  if(refined.status!=research::CosmoFamilyStatus::TargetReached)
    throw std::runtime_error("refinement did not reach its energy budget");
  const auto f=critical_hardness(refined);
  host.hessian_eV={cases[1]};
  const auto decided=research::equilibrate_cosmo_charges(refined,host);
  std::cout<<"refined J_c (eV/e^2), rank "<<refined.rank<<": ["<<f.lo<<", "<<f.hi<<"]\n"
           <<"same middle J="<<cases[1]<<" -> "<<name(decided.status);
  if(decided.stable)
    std::cout<<", x="<<decided.stable->coefficients[0]<<" +/- "
             <<decided.stable->coefficient_error_radius<<" e, relaxed energy ["
             <<decided.stable->lower_eV<<", "<<decided.stable->upper_eV<<"] eV";
  std::cout<<'\n';

  // Independent dense surface solves: the quadratic second difference is
  // exact in arithmetic, so this critical gas hardness has no step-size error.
  r.continuum_solver=sk::ContinuumSolver::DenseCollocation;
  auto direct=[&](double x) {
    r.electrostatic_sources={{modes.positions[0],.8+x},{modes.positions[1],.2-x}};
    return sk::evaluate_cpu(r).energy;
  };
  const double e0=direct(0), ep=direct(1), em=direct(-1);
  const double critical=2*e0-ep-em;
  std::cout<<"dense J_c = "<<critical<<" eV/e^2\n";
  const Status truth=cases[1]>critical ? Status::Stable : Status::NegativeCurvature;
  if(critical<c.lo-1e-11 || critical>c.hi+1e-11 || critical<f.lo-1e-11 ||
     critical>f.hi+1e-11 || decided.status!=truth)
    throw std::runtime_error("critical-hardness bracket or refined classification missed the dense result");
  if (decided.stable) {
    const double b=host.linear_eV[0]+.5*(ep-em),x=-b/(cases[1]-critical);
    const double energy=host.constant_eV+e0+.5*b*x;
    const auto& s=*decided.stable;
    if (std::abs(x-s.coefficients[0])>s.coefficient_error_radius+1e-9 ||
        energy<s.lower_eV-1e-11 || energy>s.upper_eV+1e-11)
      throw std::runtime_error("relaxed energy or charge interval missed the dense solution");
  }
  return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
