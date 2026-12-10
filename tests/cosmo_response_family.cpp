#include <SolventKernals/CosmoResponseFamily.hpp>
#include <SolventKernals/CosmoEnergyBound.hpp>
#include "libsolvent/libsolvent.hpp"
#include "../examples/continuum_example_molecule.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

using namespace libsolvent;
using namespace SolventKernals::research;
namespace {
using V=std::vector<double>;
using Clock=std::chrono::steady_clock;
std::size_t peak_rss_bytes(){
#if defined(__unix__) || defined(__APPLE__)
  struct rusage usage{};if(getrusage(RUSAGE_SELF,&usage)!=0)return 0;
#ifdef __APPLE__
  return static_cast<std::size_t>(usage.ru_maxrss);
#else
  return static_cast<std::size_t>(usage.ru_maxrss)*1024;
#endif
#else
  return 0;
#endif
}
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
void check(bool p,const char* reason){if(!p)throw std::runtime_error(reason);}
void near(double a,double b,double tolerance,const char* msg){if(!(std::abs(a-b)<=tolerance)){std::cerr<<msg<<": "<<std::setprecision(17)<<a<<" vs "<<b<<" (tol "<<tolerance<<")\n";throw std::runtime_error(msg);}}
template<class F>void rejects(F f,const char* msg){try{f();}catch(const std::exception&){return;}throw std::runtime_error(msg);}
SolvationRequest cavity(std::size_t waters,ParallelBackend backend=ParallelBackend::Serial){
  SolvationRequest r; r.model=ModelKind::COSMO;r.continuum_cavity=ContinuumCavity::SWIG;
  r.continuum_solver=ContinuumSolver::MatrixFree;r.molecule=examples::water_cluster(waters);
  r.solvent=solvent_parameters("water");r.parallel.backend=backend;
  r.derivatives=DerivativeLevel::Energy;return r;
}
std::vector<Vec3> sites(const Molecule& m,std::size_t n,bool localized){
  // Deterministic, distinct charge quadrature positions. The compact family lies
  // within 0.06 A of one oxygen. The spread family cycles through atoms in
  // input order: with only m channels, later atoms may carry no source.
  std::vector<Vec3> s(n);
  for(std::size_t i=0;i<n;++i){
    auto v=m.atoms[localized?0:i%m.atoms.size()].position;
    double a=i+1.,r=localized?.035:.31;
    s[i]={v.x+r*std::sin(1.71*a),v.y+r*std::cos(2.13*a),v.z+r*std::sin(.91*a)};
  }return s;
}
V charges(std::size_t n,int i){
  V q(n);for(std::size_t j=0;j<n;++j)q[j]=std::sin((i+1.)*(j+1.)*.732)+.4*std::cos((i+3.)*(j+1.)*1.121);
  double nrm=std::sqrt(std::inner_product(q.begin(),q.end(),q.begin(),0.));
  for(auto& v:q)v/=nrm;
  return q;
}
void set_sources(SolvationRequest& r,const std::vector<Vec3>& s,const V& q){
  r.electrostatic_sources.clear();
  for(std::size_t j=0;j<s.size();++j)r.electrostatic_sources.push_back({s[j],q[j]});
}
double dotv(const V& x,const V& y){return std::inner_product(x.begin(),x.end(),y.begin(),0.);}
V mv(const V& a,const V& q){
  const auto m=q.size();V r(m);
  for(std::size_t j=0;j<m;++j)for(std::size_t i=0;i<m;++i)r[j]+=a[j*m+i]*q[i];
  return r;
}
double gaussian(double z,double r){return r==0?2*z/std::sqrt(std::numbers::pi):std::erf(z*r)/r;}
double distance(Vec3 x,Vec3 y){return std::hypot(x.x-y.x,x.y-y.y,x.z-y.z);}
// Independent all-source oracle. Assemble the symmetric operator from plain
// erf, not the library matrix-free action. With A=LL^T, the exact energy
// tensor is -K (L^-1 B)^T (L^-1 B); no per-query factorizations or solves.
V dense_tensor(const SolvationRequest& r,const std::vector<Vec3>& s){
  std::vector<SwigSurfacePoint> p;
  for(const auto& x:swig_cavity_surface(r).points)if(x.exposure>0.)p.push_back(x);
  std::size_t n=p.size(),m=s.size();V l(n*n),w(n),y(n*m),tensor(m*m);
  for(std::size_t i=0;i<n;++i){
    double zi=p[i].gaussian_exponent;w[i]=std::sqrt(p[i].exposure/(zi*std::sqrt(2./std::numbers::pi)));
    for(std::size_t k=0;k<m;++k)y[i*m+k]=w[i]*gaussian(zi,distance(p[i].position,s[k]));
    for(std::size_t j=0;j<=i;++j){
      double zj=p[j].gaussian_exponent;
      double v=i==j?1.:w[i]*w[j]*gaussian(zi*zj/std::hypot(zi,zj),distance(p[i].position,p[j].position));
      for(std::size_t k=0;k<j;++k)v-=l[i*n+k]*l[j*n+k];
      if(i==j){check(v>0,"non-SPD dense Gram");l[i*n+j]=std::sqrt(v);}
      else l[i*n+j]=v/l[j*n+j];
    }
    for(std::size_t j=0;j<i;++j)for(std::size_t k=0;k<m;++k)y[i*m+k]-=l[i*n+j]*y[j*m+k];
    for(std::size_t k=0;k<m;++k)y[i*m+k]/=l[i*n+i];
  }
  const double K=.5*14.3996454784255*(r.solvent.dielectric-1.)/(r.solvent.dielectric+r.solvent.cosmo_dielectric_offset);
  for(std::size_t j=0;j<m;++j)for(std::size_t k=0;k<m;++k){
    double a=0;for(std::size_t i=0;i<n;++i)a+=y[i*m+j]*y[i*m+k]; tensor[j*m+k]=-K*a;
  }return tensor;
}
// Test the Loewner order for the whole charge space, including nearly singular
// cancellation modes; diagonal padding (eV/e^2) covers dense roundoff only.
void psd(V a,std::size_t m,double pad,const char* msg){
  for(std::size_t i=0;i<m;++i){a[i*m+i]+=pad;
    for(std::size_t j=0;j<=i;++j){
      double t=a[i*m+j];for(std::size_t k=0;k<j;++k)t-=a[i*m+k]*a[j*m+k];
      if(i==j){check(t>0,msg);a[i*m+j]=std::sqrt(t);}else a[i*m+j]=t/a[j*m+j];
    }
  }
}
void mode_regression(const SolvationRequest& r){
  // Each column is a fixed real-space charge shape; the modes deliberately
  // have different norms and overlap. Column 0 models a fixed background
  // when its coefficient is one. Columns 1,2 transfer charge; 3=1+2.
  CosmoSourceModes modes;
  modes.positions=sites(r.molecule,5,false);
  modes.mode_count=4;
  // Dyadic weights make the zero sums and column-3 dependence exact in binary.
  modes.weights={-.75, -1.,  -.5,   -1.5,
                  .25,  .5,   .125,  .625,
                  .25,  .25,  .25,   .5,
                  .125, .125, .375,  .5,
                  .125, .125,-.25,  -.125};
  const auto m=modes.mode_count,n=modes.positions.size();
  CosmoFamilyOptions o;o.target_width_eV=1e-6;
  const auto family=build_cosmo_response_family(r,modes,o);
  check(family.status==CosmoFamilyStatus::TargetReached&&family.source_count==m&&family.point_count==n,
        "mode space has wrong size or did not converge");
  auto d=dense_tensor(r,modes.positions);V exact_modes(m*m);
  for(std::size_t i=0;i<m;++i)for(std::size_t j=0;j<m;++j)
    for(std::size_t a=0;a<n;++a)for(std::size_t b=0;b<n;++b)
      exact_modes[i*m+j]+=modes.weights[a*m+i]*d[a*n+b]*modes.weights[b*m+j];
  V upper(m*m),lower(m*m);
  for(std::size_t i=0;i<m*m;++i){
    upper[i]=family.upper_matrix_eV[i]-exact_modes[i];
    lower[i]=family.width_matrix_eV[i]-upper[i];
  }
  psd(upper,m,3e-10,"mode-space upper misses exact matrix");
  psd(lower,m,3e-10,"mode-space lower misses exact matrix");
  for(const V a:{V{1.,.7,-.14,.26},V{0.,.7,-.7,.19},V{0.,1.,1.,-1.}}){
    V physical(n);for(std::size_t j=0;j<n;++j)for(std::size_t i=0;i<m;++i)
      physical[j]+=modes.weights[j*m+i]*a[i];
    auto full=r;full.parallel.backend=ParallelBackend::Serial;
    full.continuum_solver=ContinuumSolver::DenseCollocation;set_sources(full,modes.positions,physical);
    full.reaction_potential_points=modes.positions;
    const auto ref=solve(full);const auto online=family.evaluate(a);
    check(online.lower_eV<=ref.energy+2e-10 && online.upper_eV>=ref.energy-2e-10,"mixed source mode misses physical energy");
    check(online.width_eV<=o.target_width_eV*dotv(a,a)+2e-11,"coefficient sphere width");
    for(std::size_t i=0;i<m;++i){
      double projected_phi=0.;for(std::size_t j=0;j<n;++j)
        projected_phi+=modes.weights[j*m+i]*ref.reaction_potential[j];
      near(projected_phi,online.potential_eV_per_e.at(i),online.potential_error_bound_eV_per_e.at(i)+2e-10,
           "mode conjugate potential vs physical potential");
    }
    if(a[3]==-1.){near(online.upper_eV,0.,3e-10,"dependent modes give false energy");near(online.width_eV,0.,3e-10,"dependent modes give false width");}
  }
  auto bad=modes;bad.weights.pop_back();
  rejects([&]{build_cosmo_response_family(r,bad,o);},"wrong mode weight shape");
  bad=modes;bad.weights[3]=std::numeric_limits<double>::infinity();
  rejects([&]{build_cosmo_response_family(r,bad,o);},"nonfinite mode weight");
}
void regression(){
  auto r=cavity(1);
  auto s=sites(r.molecule,5,false);s.push_back(s[1]);s[3]=swig_cavity_surface(r).points.front().position;
  const auto m=s.size();const V exact=dense_tensor(r,s);
  auto full=r;full.continuum_solver=ContinuumSolver::DenseCollocation;
  const V mix=charges(m,11);set_sources(full,s,mix);full.reaction_potential_points=s;
  const auto direct=solve(full);const V phi=mv(exact,mix);
  near(dotv(mix,phi),direct.energy,2e-10,"independent tensor vs original dense LU energy");
  for(std::size_t j=0;j<m;++j)near(2.*phi[j],direct.reaction_potential[j],5e-9,"original dense LU potentials");
  for(auto backend:{ParallelBackend::Serial,ParallelBackend::Kokkos}){
    r.parallel.backend=backend;mode_regression(r);CosmoFamilyOptions opts;opts.target_width_eV=1e-6;
    const auto f=build_cosmo_response_family(r,s,opts);
    check(f.status==CosmoFamilyStatus::TargetReached && f.max_width_eV<=opts.target_width_eV &&
          f.source_count==m && f.active_points>0,"family did not meet the uniform width");
    auto envelope=[&](const auto& fam){
      auto& U=fam.upper_matrix_eV;auto& W=fam.width_matrix_eV;
      check(U.size()==m*m&&W.size()==m*m,"coefficient shapes");
      V d1(m*m),d2(m*m),global(m*m);
      for(std::size_t i=0;i<m;++i)for(std::size_t j=0;j<m;++j){auto k=i*m+j;
        near(U[k],U[j*m+i],1e-12,"U symmetry");near(W[k],W[j*m+i],1e-12,"W symmetry");
        d1[k]=U[k]-exact[k];d2[k]=W[k]-d1[k];global[k]=(i==j?fam.max_width_eV:0.)-W[k];}
      psd(d1,m,2e-10,"upper tensor does not dominate the dense tensor");
      psd(d2,m,2e-10,"lower tensor exceeds dense tensor");
      psd(global,m,2e-10,"max_width_eV does not cover the whole unit sphere");
    };
    envelope(f);
    for(int trial=0;trial<14;++trial){
      auto q=charges(m,trial);
      if(trial==0){q.assign(m,0.);q[1]=1.;q.back()=-1.;}
      if(trial==1){q[1]=.999999;q.back()=-1.000001;}
      if(trial==2)for(auto& x:q)x*=3.5;
      if(trial==3)q.assign(m,0.);
      const auto a=f.evaluate(q);const auto ref=mv(exact,q);const auto g=mv(f.upper_matrix_eV,q);
      double e=dotv(q,ref),width=dotv(q,mv(f.width_matrix_eV,q));
      near(a.upper_eV,dotv(q,g),3e-12,"upper quadratic convention");
      near(a.width_eV,width,3e-12,"width quadratic convention");
      near(a.upper_eV-a.lower_eV,a.width_eV,3e-12,"energy width");
      check(a.lower_eV<=e+2e-11 && a.upper_eV>=e-2e-11,"missed signed-source energy");
      check(a.width_eV<=dotv(q,q)*opts.target_width_eV+3e-11,"unit sphere scaling");
      if(trial==0){near(a.upper_eV,0.,2e-11,"coincident opposite sources yield spurious energy");near(a.width_eV,0.,2e-11,"spurious width for null source");}
      for(std::size_t j=0;j<m;++j){
        near(a.potential_eV_per_e.at(j),2*g[j],3e-12,"source gradient is dU/dq");
        auto qp=q,qm=q;double h=1e-3;qp[j]+=h;qm[j]-=h;
        double fd=(f.evaluate(qp).upper_eV-f.evaluate(qm).upper_eV)/(2*h);
        near(a.potential_eV_per_e[j],fd,8e-10,"charge finite difference");
        double bound=2*std::sqrt(std::max(0.,f.width_matrix_eV[j*m+j])*std::max(0.,a.width_eV));
        near(a.potential_error_bound_eV_per_e.at(j),bound,3e-11,"public potential bound");
        near(a.potential_eV_per_e[j],2*ref[j],a.potential_error_bound_eV_per_e[j]+8e-10,"componentwise potential bound");
      }
    }
    for(std::size_t cap:{0u,2u}){
      opts.max_rank=cap;auto limited=build_cosmo_response_family(r,s,opts);
      check(limited.rank==cap && limited.status==CosmoFamilyStatus::RankLimit,"unexpected rank cap status");envelope(limited);
      check(limited.evaluate(mix).width_eV>0.,"cap silently discarded uncertainty");
    }
    opts.overlap_scale=16.;auto failed=build_cosmo_response_family(r,s,opts);
    check(failed.status==CosmoFamilyStatus::NoPositiveMinorant,"nonpositive floor");
    rejects([&]{failed.evaluate(mix);},"query succeeded without minorant");
    rejects([&]{f.evaluate(V(m+1));},"wrong dimension accepted");
    rejects([&]{auto bad=mix;bad[0]=std::numeric_limits<double>::quiet_NaN();f.evaluate(bad);},"NaN charge accepted");
    std::cout<<"family: backend="<<(backend==ParallelBackend::Serial?"Serial":"Kokkos")
      <<" sources="<<m<<" active="<<f.active_points<<" rank="<<f.rank<<" width="<<f.max_width_eV<<'\n';
  }
}
template<class T>void array(std::ostream& os,const std::vector<T>& v){
  os<<"[";for(std::size_t i=0;i<v.size();++i){if(i)os<<",";os<<v[i];}os<<"]";
}
void positions(const std::vector<Vec3>& s){std::cout<<"[";for(std::size_t j=0;j<s.size();++j){
  if(j)std::cout<<",";std::cout<<"["<<s[j].x<<","<<s[j].y<<","<<s[j].z<<"]";}std::cout<<"]";}
void benchmark(const std::string& method,std::size_t waters,std::size_t m,std::size_t count,
               double target,bool localized,bool matrix_scan){
  auto r=cavity(waters,ParallelBackend::Kokkos);const auto s=sites(r.molecule,m,localized);
  auto base=r;base.swig.reciprocal_cg=true;base.reaction_potential_points=s;
  std::vector<V> qs(count);for(std::size_t i=0;i<count;++i)qs[i]=charges(m,static_cast<int>(i));
  if(method=="surface"){
    // The optional optimized BLAS comparator receives only quadrature, not
    // candidate coefficients. Account for generating the cavity in its setup.
    auto tick=Clock::now();auto surf=swig_cavity_surface(r);double secs=elapsed(tick);
    std::cout<<"{\"surface_seconds\":"<<secs<<",\"dielectric\":"<<r.solvent.dielectric
      <<",\"offset\":"<<r.solvent.cosmo_dielectric_offset<<",\"sources\":";positions(s);
    std::cout<<",\"surface\":[";bool first=true;
    for(const auto& p:surf.points)if(p.exposure>0.){
      if(!first)std::cout<<",";first=false;
      std::cout<<"["<<p.position.x<<","<<p.position.y<<","<<p.position.z<<","<<p.exposure<<","<<p.gaussian_exponent<<"]";
    }
    std::cout<<"],\"charges\":[";for(std::size_t i=0;i<count;++i){if(i)std::cout<<",";array(std::cout,qs[i]);}std::cout<<"]}\n";return;
  }
  std::vector<V> phis(count),phi_errors(count);V e(count),widths(count),times(count);
  std::size_t rank=0,passes=0,active=0;double maxwidth=0;
  { // Runtime and dispatch warm-up only (excluded); preparation below is cold.
    auto w=matrix_scan?cavity(1,ParallelBackend::Kokkos):base;
    if(matrix_scan){w.swig.reciprocal_cg=true;}else set_sources(w,s,qs[0]);
    const auto v=solve(w);check(v.converged,"warmup failed");
  }
  auto t=Clock::now();double prep=0;
  if(method=="family"){
    CosmoFamilyOptions opts;opts.target_width_eV=target;opts.max_rank=256;
    auto f=build_cosmo_response_family(r,s,opts);Kokkos::fence();prep=elapsed(t);
    check(f.status==CosmoFamilyStatus::TargetReached,"family missed requested width in benchmark");
    rank=f.rank;passes=f.pair_passes;active=f.active_points;maxwidth=f.max_width_eV;
    t=Clock::now();
    for(std::size_t i=0;i<count;++i){
      auto a=f.evaluate(qs[i]);e[i]=a.upper_eV;widths[i]=a.width_eV;phis[i]=std::move(a.potential_eV_per_e);phi_errors[i]=std::move(a.potential_error_bound_eV_per_e);
      times[i]=elapsed(t);
    }
  } else if(method=="columns"){
    // A strong competitor: solve ONLY m strict unit sources, cache the
    // symmetric reaction matrix, then perform the same O(m^2) online query.
    V tensor(m*m);
    for(std::size_t i=0;i<m;++i){
      V unit(m);unit[i]=1.;set_sources(base,s,unit);
      auto sol=solve(base);check(sol.converged&&sol.residual<=base.continuum_iteration.relative_tolerance,"unconverged column");
      for(std::size_t j=0;j<m;++j) tensor[j*m+i]=sol.reaction_potential.at(j);
    }
    for(std::size_t j=0;j<m;++j)for(std::size_t k=0;k<j;++k)
      tensor[j*m+k]=tensor[k*m+j]=.5*(tensor[j*m+k]+tensor[k*m+j]);
    Kokkos::fence();prep=elapsed(t);t=Clock::now();
    for(std::size_t i=0;i<count;++i){
      phis[i]=mv(tensor,qs[i]);e[i]=.5*dotv(qs[i],phis[i]);times[i]=elapsed(t);
    }
  } else if(method=="direct"||method=="budget"){
    if(method=="budget")base.reaction_potential_points.clear();
    t=Clock::now();for(std::size_t i=0;i<count;++i){
      set_sources(base,s,qs[i]);
      if(method=="direct"){
        auto sol=solve(base);check(sol.converged&&sol.residual<=base.continuum_iteration.relative_tolerance,"direct solve failed");
        e[i]=sol.energy;phis[i]=std::move(sol.reaction_potential);
      }else{
        CosmoBoundOptions o;o.target_width_eV=target*dotv(qs[i],qs[i]);
        auto result=cosmo_energy_bound(base,o);check(result.status==CosmoBoundStatus::TargetReached,"single-query budget not reached");
        e[i]=result.window->upper_eV;widths[i]=result.window->width_eV;
      }
      Kokkos::fence();times[i]=elapsed(t);
    }
  }else throw std::invalid_argument("unknown benchmark method");
  std::cout<<"{\"method\":\""<<method<<"\",\"space\":\""<<Kokkos::DefaultExecutionSpace::name()
    <<"\",\"host_threads\":"<<parallel_capabilities().host_thread_count<<",\"prep_s\":"<<prep
    <<",\"process_peak_rss_bytes\":"<<peak_rss_bytes()<<",\"active_points\":"<<active<<",\"rank\":"<<rank<<",\"passes\":"<<passes<<",\"max_width_eV\":"<<maxwidth<<",\"online_cumulative_s\":";
  array(std::cout,times);std::cout<<",\"energy_eV\":";array(std::cout,e);std::cout<<",\"width_eV\":";array(std::cout,widths);
  std::cout<<",\"potentials\":[";for(std::size_t i=0;i<count;++i){if(i)std::cout<<",";array(std::cout,phis[i]);}std::cout<<"],\"potential_bounds\":[";
  for(std::size_t i=0;i<count;++i){if(i)std::cout<<",";array(std::cout,phi_errors[i]);}std::cout<<"]}\n";
}
}
int main(int argc,char** argv)try{
  std::cout<<std::setprecision(17);
  if(argc==1){
    auto r=cavity(1);auto opts=CosmoFamilyOptions{};opts.max_rank=0;
    const auto f=build_cosmo_response_family(r,sites(r.molecule,2,false),opts);
    check(!Kokkos::is_initialized()&&f.status==CosmoFamilyStatus::RankLimit,"CPU API must work before Kokkos is initialized");
    Kokkos::ScopeGuard guard;regression();return 0;
  }
  if((argc!=9&&argc!=10)||std::string(argv[1])!="--bench"||(argc==10&&std::string(argv[9])!="--matrix-scan"))throw std::invalid_argument(
    "--bench METHOD WATERS SOURCES QUERIES THREADS UNIT_WIDTH_EV {compact|spread} [--matrix-scan]");
  auto m=std::stoull(argv[4]),count=std::stoull(argv[5]);auto width=std::stod(argv[7]);
  std::string family=argv[8];check(m>0&&count>0&&width>0&&(family=="compact"||family=="spread"),"invalid fixture");
  Kokkos::InitializationSettings settings;settings.set_num_threads(std::stoi(argv[6]));Kokkos::ScopeGuard guard(settings);
  benchmark(argv[2],std::stoull(argv[3]),m,count,width,family=="compact",argc==10);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
