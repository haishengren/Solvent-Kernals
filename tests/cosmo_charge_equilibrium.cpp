#include <SolventKernals/CosmoChargeEquilibrium.hpp>
#include <libsolvent/libsolvent.hpp>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace SolventKernals::research;
using V = std::vector<double>;
using M3 = std::array<double,9>;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void close(double a, double b, double tol, const char* message) {
  if (!(std::abs(a-b) <= tol)) {
    std::cerr << message << ": got " << a << ", expected " << b << '\n';
    throw std::runtime_error(message);
  }
}

// Full tensor in the order (fixed, x, y). Its first column is an actual
// background, not a charge to relax; both background/free couplings matter.
constexpr M3 U{-4.2, .40,-.20,   .40,-.85, .15,  -.20,.15,-.55};
constexpr M3 W{ .19,-.04,.025,  -.04, .12,.025,  .025,.025,.09};
CosmoResponseFamily bracket(const M3& upper, const M3& width) {
  CosmoResponseFamily f;
  f.status=CosmoFamilyStatus::RankLimit;
  f.source_count=3;
  f.upper_matrix_eV.assign(upper.begin(),upper.end());
  f.width_matrix_eV.assign(width.begin(),width.end());
  return f;
}
M3 subtract(const M3& a, const M3& b, double scale=1.) {
  M3 r{};for (int i=0;i<9;++i) r[i]=a[i]-scale*b[i];return r;
}
QuadraticChargeHost host() {
  QuadraticChargeHost h;
  h.constant_eV=2.15;h.linear_eV={-0.72,0.93};
  h.hessian_eV={4.20,-.60,-.60,3.90};
  return h;
}
struct Minimum { double x,y,energy,curvature; };
// Explicit solution of a 2D quadratic, independent of the small eigensolver
// and minimization used by the API. q^T T q already includes the solvent half.
Minimum exact_min(const M3& t,const QuadraticChargeHost& h) {
  double a=h.hessian_eV[0]+2*t[4],b=h.hessian_eV[1]+2*t[5],d=h.hessian_eV[3]+2*t[8];
  double r=h.linear_eV[0]+2*t[1],s=h.linear_eV[1]+2*t[2];
  double det=a*d-b*b;
  require(a>0 && det>0,"manufactured supposed equilibrium is not a minimum");
  double x=(b*s-d*r)/det, y=(b*r-a*s)/det;
  return {x,y,h.constant_eV+t[0]+.5*(r*x+s*y),
          .5*(a+d-std::hypot(a-d,2*b))};
}
void stable() {
  M3 zero{};
  auto h=host();
  auto exact=equilibrate_cosmo_charges(bracket(U,zero),h);
  require(exact.status==CosmoEquilibriumStatus::Stable && exact.stable.has_value(),"exact stable status");
  auto e=exact_min(U,h);
  const auto& z=*exact.stable;
  require(z.coefficients.size()==2,"fixed background may not be a free variable");
  close(z.coefficients[0],e.x,2e-12,"x: linear/background sign");
  close(z.coefficients[1],e.y,2e-12,"y: linear/background sign");
  close(z.lower_eV,e.energy,2e-12,"lower exact relaxed energy and constant");
  close(z.upper_eV,e.energy,2e-12,"upper exact relaxed energy and constant");
  require(z.coefficient_error_radius>=0 && z.coefficient_error_radius<1e-6,
          "exact tensor gives a loose charge radius");

  const auto f=bracket(U,W);
  auto bounded=equilibrate_cosmo_charges(f,h);
  require(bounded.status==CosmoEquilibriumStatus::Stable && bounded.stable.has_value(),"bounded stable status");
  const auto& z2=*bounded.stable;
  require(z2.coefficients.size()==2 && std::isfinite(z2.coefficient_error_radius)
          && bounded.lower_curvature_eV>0,"missing stability or coefficients");
  // Every one of these models is consistent with the same enclosure; the last
  // correction is anisotropic and is not a scalar interpolation of endpoints.
  const std::array<double,3> v{.5,1.,-.75};
  M3 d{};for (int i=0;i<3;++i) for (int j=0;j<3;++j) d[3*i+j]=.018*v[i]*v[j];
  // W-d is strictly diagonally dominant with positive diagonal.
  for (int i=0;i<3;++i) {
    double floor=W[3*i+i]-d[3*i+i];
    for (int j=0;j<3;++j) if (j!=i) floor-=std::abs(W[3*i+j]-d[3*i+j]);
    require(floor>0,"invalid manufactured matrix enclosure");
  }
  for (const auto& t : {U,subtract(U,W),subtract(U,W,.48),subtract(U,d)}) {
    auto m=exact_min(t,h);
    require(z2.lower_eV<=m.energy+2e-12 && m.energy<=z2.upper_eV+2e-12,
            "consistent model outside reported relaxed energy range");
    require(std::hypot(m.x-z2.coefficients[0],m.y-z2.coefficients[1])
            <=z2.coefficient_error_radius+2e-12,"consistent minimizer outside coefficient ball");
    require(bounded.lower_curvature_eV<=m.curvature+3e-12,"curvature floor too large");
  }
  require(z2.width_eV>0 && z2.coefficient_error_radius>0,"nonzero-width fixture collapsed");
  close(z2.width_eV,z2.upper_eV-z2.lower_eV,2e-12,"physical width differs from interval");
  auto huge=h;huge.constant_eV+=1e15;
  auto translated=equilibrate_cosmo_charges(f,huge);
  require(translated.stable.has_value(),"huge harmless energy offset changed stability");
  close(translated.stable->width_eV,z2.width_eV,2e-12,"large gas offset destroyed width");
  close(translated.stable->coefficient_error_radius,z2.coefficient_error_radius,2e-12,
        "large gas offset corrupted charge error radius");
  h.constant_eV+=11.75;
  const auto shifted=equilibrate_cosmo_charges(f,h);
  require(shifted.stable.has_value(),"adding a constant changed stability");
  close(shifted.stable->lower_eV-z2.lower_eV,11.75,1e-12,"gas-phase offset (lower)");
  close(shifted.stable->upper_eV-z2.upper_eV,11.75,1e-12,"gas-phase offset (upper)");
  close(shifted.stable->coefficients[0],z2.coefficients[0],1e-13,"offset changed free charge");
}
void curvature() {
  auto h=host();
  const auto f=bracket(U,W);
  // J_gas+2*U_ff has positive diagonal but a negative eigenvalue -0.7.
  h.hessian_eV={2.-2*U[4],2.7-2*U[5],2.7-2*U[7],2.-2*U[8]};
  auto result=equilibrate_cosmo_charges(f,h);
  require(result.status==CosmoEquilibriumStatus::NegativeCurvature && !result.stable,
          "negative-curvature certificate not distinguished");
  require(result.instability_direction.size()==2,"returned witness varies the fixed background");
  auto x=result.instability_direction[0],y=result.instability_direction[1];
  double n=x*x+y*y;
  require(n>0 && std::isfinite(n),"missing instability direction");
  close(n,1.,1e-12,"witness not normalized");
  double u=(2*x*x+5.4*x*y+2*y*y)/n;
  require(u<0 && result.witness_curvature_eV<0,"witness does not destabilize the upper tensor");
  close(result.witness_curvature_eV,u,1e-12,"witness curvature does not match upper model");
  // Same interval, one model stable, another unstable: a yes/no classification would be unsound.
  h.hessian_eV={.10-2*U[4],-2*U[5],-2*U[7],1.-2*U[8]};
  auto unknown=equilibrate_cosmo_charges(f,h);
  require(unknown.status==CosmoEquilibriumStatus::Inconclusive && !unknown.stable &&
          unknown.instability_direction.empty(),"crossing interval must be inconclusive");
  // Exact flat direction with no linear driving term: infinitely many minima;
  // neither strict negative curvature nor a unique strongly stable minimum.
  h.linear_eV={-2*U[1],-2*U[2]};
  h.hessian_eV={-2*U[4],-2*U[5],-2*U[7],1.-2*U[8]};
  auto flat=equilibrate_cosmo_charges(bracket(U,M3{}),h);
  require(flat.status==CosmoEquilibriumStatus::Inconclusive && !flat.stable &&
          flat.instability_direction.empty(),"exact zero curvature misclassified");
}
void gaussian() {
  using namespace libsolvent;
  SolvationRequest req;
  req.model=ModelKind::COSMO;req.continuum_cavity=ContinuumCavity::SWIG;
  req.continuum_solver=ContinuumSolver::MatrixFree;req.parallel.backend=ParallelBackend::Serial;
  req.solvent=solvent_parameters("water");req.derivatives=DerivativeLevel::Energy;
  req.molecule.atoms={{6,0.,1.8,{0,0,0}}};
  CosmoSourceModes modes;
  modes.positions={{.21,.1,.05},{.91,-.15,.21}};modes.mode_count=2;
  modes.weights={.8,1., .2,-1.};  // background +1 e, charge-transfer mode has net zero
  CosmoFamilyOptions opt;opt.target_width_eV=1e-7;
  const auto family=build_cosmo_response_family(req,modes,opt);
  require(family.status==CosmoFamilyStatus::TargetReached,"small physical family did not converge");
  req.continuum_solver=ContinuumSolver::DenseCollocation;
  auto direct=[&](double t) {
    req.electrostatic_sources={{modes.positions[0],.8+t},{modes.positions[1],.2-t}};
    return solve(req).energy;
  };
  double e0=direct(0),ep=direct(1),em=direct(-1);
  double a=.5*(ep+em)-e0,b=.5*(ep-em);
  QuadraticChargeHost h;h.constant_eV=3.25;h.linear_eV={-1.25};h.hessian_eV={7.+std::abs(2*a)};
  double curvature=h.hessian_eV[0]+2*a,x=-(h.linear_eV[0]+b)/curvature;
  const double reference=direct(x)+h.constant_eV+h.linear_eV[0]*x+.5*h.hessian_eV[0]*x*x;
  const auto result=equilibrate_cosmo_charges(family,h);
  require(result.status==CosmoEquilibriumStatus::Stable && result.stable,"physical stable equilibrium");
  const auto& s=*result.stable;
  require(s.coefficients.size()==1 && reference>=s.lower_eV-2e-11 && reference<=s.upper_eV+2e-11,
          "independent physical dense energy outside interval");
  require(std::abs(s.coefficients[0]-x)<=s.coefficient_error_radius+2e-11,
          "independently relaxed charge outside ball");
  std::cout<<"SWIG charge-transfer minimum: "<<x<<" e, "<<reference<<" eV, energy width "
           <<s.upper_eV-s.lower_eV<<" eV, coefficient radius "<<s.coefficient_error_radius<<" e\n";
}
}
int main() try {stable();curvature();gaussian();return 0;}
catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
