#include <libsolvent/model.hpp>
#include "../src/rism_oz_stencil_projection.hpp"
#include <libsolvent/rism_oz_stages.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace libsolvent;

namespace {
void check(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}
// Use an explicitly asymmetric two-site periodic convolution, with an affine
// uniform term different for each site. None of these fields solves a closure.
void check_translation_subspace() {
  constexpr std::size_t n=4, cells=n*n*n, size=2*cells;
  using Field=std::array<double,size>;
  auto response=[](const Field &c) {
    Field h{};
    for(std::size_t i=0;i<size;++i) {
      const std::size_t site=i/cells, k=i%cells;
      const auto shifted=(k+n*n)%cells;
      h[i]=.68*c[i]+(site==0?.12:-.08)*c[(1-site)*cells+shifted]+.013*(1+site);
    }
    return h;
  };
  Field c{},cp{},g{},gp{},u{},cr{},gr{};
  for(std::size_t i=0;i<size;++i) {
    c[i]=.17*std::sin(.41*i);
    cp[i]=c[i]+.007*std::cos(.33*i);
    u[i]=.14*std::cos(.11*i);
  }
  const auto h=response(c),hp=response(cp);
  for(std::size_t i=0;i<size;++i) {g[i]=h[i]-c[i];gp[i]=hp[i]-cp[i];}
  for(bool mirror: {false,true}) {
    const detail::OzStencilBasis basis{c.data(),g.data(),cp.data(),gp.data(),
                                       n,n*n,10.,mirror};
    const int rank=mirror?3:2;
    const double weight[3]={.04,-.03,.02};
    for(std::size_t i=0;i<size;++i){
      auto v=basis.at(i);
      cr[i]=v.c;gr[i]=v.g;
      for(int j=0;j<rank;++j) {cr[i]+=weight[j]*v.dc[j];gr[i]+=weight[j]*v.dg[j];}
    }
    const auto exact=response(cr);
    for(std::size_t i=0;i<size;++i)
      check(std::abs(exact[i]-(cr[i]+gr[i]))<2e-15,"affine OZ response lost under translation");
    detail::OzStencilFit fit{basis,u.data(),1.,true};
    detail::OzStencilGram expected{}, measured{};
    auto residual=[](double b,double g,double c) {return std::expm1(b+g)-g-c;};
    for(std::size_t i=0;i<size;++i) {
      fit(i,measured);
      auto p=basis.at(i);
      const double b=-u[i],r=residual(b,p.g,p.c);
      double J[3]{};
      for(int j=0;j<rank;++j) {
        const double e=1e-5;
        J[j]=(residual(b,p.g+e*p.dg[j],p.c+e*p.dc[j])-
              residual(b,p.g-e*p.dg[j],p.c-e*p.dc[j]))/(2*e);
        expected.rhs[j]-=r*J[j];
        for(int k=0;k<=j;++k)expected.gram[j*(j+1)/2+k]+=J[j]*J[k];
      }
    }
    for(int i=0;i<3;++i)check(std::abs(expected.rhs[i]-measured.rhs[i])<1e-9,"incorrect tangent RHS");
    for(int i=0;i<6;++i)check(std::abs(expected.gram[i]-measured.gram[i])<1e-9,"incorrect tangent Gram");
  }
}
SolvationRequest molecule(RismClosure closure, ParallelBackend backend) {
  SolvationRequest q;
  q.model = ModelKind::RISM3D;
  q.parallel.backend = backend;
  q.derivatives = DerivativeLevel::Hessian;
  q.grid_points = 6;
  q.grid_spacing = 0.9;
  q.rism_grid_center = {0.3, -0.2, 0.25};
  q.molecule.atoms = {{1, .003, 1., {-.42, .18, -.13}, .75, .00035},
                      {1,-.003, 1., { .63,-.27,  .41}, .68, .00022}};
  q.solvent.rism_sites = {{"A", .12, .035, 1, .83, .00025},
                          {"B",-.12, .035, 1, .77, .00031}};
  const std::size_t n = q.grid_points, m = n*n*n;
  auto &chi = q.solvent.rism_bulk_susceptibility;
  chi.assign(4*m, 0.);
  chi[0] = chi[3*m] = .83;
  chi[m + 1] = chi[2*m + n - 1] = .07;
  q.rism_charge_smearing = .47;
  q.rism_long_range_treatment = RismLongRangeTreatment::NeutralSolvent;
  q.rism_closure = closure;
  q.rism_mixing = .6;
  q.rism_iteration.acceleration = RismAcceleration::DIIS;
  q.reaction_potential_points = {{.21, .09, 1.6}};
  q.convergence_threshold = 1e-12;
  q.max_iterations = 400;
  return q;
}
void compare(const SolvationResult &a,const SolvationResult &b) {
  check(a.converged && b.converged, "closure did not converge");
  check(b.hessian_source == HessianSource::CentralDifferenceReference,
        "seed changed derivative provenance");
  check(std::abs(a.energy-b.energy)<1e-14 && a.gradient.size()==2 &&
        b.gradient.size()==2 && a.reaction_potential.size()==1 &&
        b.reaction_potential.size()==1 &&
        std::abs(a.reaction_potential[0]-b.reaction_potential[0])<1e-14,
        "base geometry was changed");
  for (std::size_t i=0;i<2;++i)
    check(norm(a.gradient[i]-b.gradient[i])<1e-14,"base gradient changed");
  check(a.hessian.size()==36 && b.hessian.size()==36, "Hessian shape");
  for (std::size_t i=0;i<36;++i)
    check(std::abs(a.hessian[i]-b.hessian[i])<3e-8,"displaced Hessian mismatch");
  check(b.rism_hessian_plus_iterations>=6 && b.rism_hessian_minus_iterations>=6 &&
        b.rism_hessian_max_residual<=1e-12,"displacements not independently converged");
}
}
int main(int argc, char **argv) try {
  Kokkos::ScopeGuard guard(argc,argv);
  check_translation_subspace();
  for (auto backend : {ParallelBackend::Serial, ParallelBackend::Kokkos}) {
    for (auto closure : {RismClosure::KH, RismClosure::HNC}) {
      auto q=molecule(closure,backend);
      const auto cold=solve(q);
      for (auto mode : {RismHessianSeed::CopyDirect, RismHessianSeed::ReflectDirect,
                        RismHessianSeed::ClosureTransport, RismHessianSeed::ProjectedClosure}) {
        q.rism_iteration.hessian_seed=mode;
        RismOzStageProgram program(q);
        const auto &warm=program.run();
        compare(cold,warm);
        check(warm.rism_hessian_plus_iterations+warm.rism_hessian_minus_iterations <
              cold.rism_hessian_plus_iterations+cold.rism_hessian_minus_iterations,
              "warm starts did not reduce this fixture's iteration count");
        if (mode==RismHessianSeed::ProjectedClosure)
          check(warm.rism_hessian_projected_starts>0 && warm.rism_hessian_projected_starts<=12,
                "projected seed was not exercised");
        if (mode==RismHessianSeed::ClosureTransport || mode==RismHessianSeed::ProjectedClosure) {
          // Restart must recompute the central state, not use the last negative displacement.
          program.restart();
          compare(cold,program.run());
        }
      }
    }
  }
  return 0;
} catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
