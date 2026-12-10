#include "SolventKernals/CosmoResponseFamily.hpp"
#include "libsolvent/parallel.hpp"
#include "libsolvent/validation.hpp"
#include "swig_geometry_floor.hpp"
#include "charge_space_modes.hpp"
#include <numeric>

namespace SolventKernals::research {
namespace rc=libsolvent::detail::reciprocal;
namespace {
using Matrix=std::vector<double>;
constexpr std::size_t lanes=8;
constexpr double eps=std::numeric_limits<double>::epsilon();

std::size_t product(std::size_t a,std::size_t b) {
  if(a && b>Matrix().max_size()/a) throw std::length_error("COSMO response block is too large");
  return a*b;
}
double dot(const Matrix& a,const Matrix& b) {
  return std::inner_product(a.begin(),a.end(),b.begin(),0.);
}
// Gram of a row-major n-by-m block. Only the lower triangle is accumulated.
Matrix gram(const Matrix& block,std::size_t n,std::size_t m) {
  Matrix a(product(m,m),0.);
  for(std::size_t i=0;i<n;++i) {
    const auto* row=block.data()+i*m;
    for(std::size_t j=0;j<m;++j) for(std::size_t k=0;k<=j;++k)
      a[j*m+k]+=row[j]*row[k];
  }
  for(std::size_t j=0;j<m;++j) for(std::size_t k=0;k<j;++k) a[k*m+j]=a[j*m+k];
  return a;
}
// Factor the final *true* residual itself, rather than its normal equations.
// Thin QR also works for dependent sources: no inverse or rank test enters a query.
Matrix residual_root(Matrix r,std::size_t n,std::size_t m,double scale) {
  for(std::size_t j=0;j<std::min(n,m);++j){
    double norm=0.;for(std::size_t i=j;i<n;++i)norm=std::hypot(norm,r[i*m+j]);
    if(norm==0)continue;
    const double first=r[j*m+j],diag=-std::copysign(norm,first);
    const double divisor=first-diag, tau=(diag-first)/diag;
    for(std::size_t i=j+1;i<n;++i)r[i*m+j]/=divisor;
    for(std::size_t k=j+1;k<m;++k){
      double h=r[j*m+k];for(std::size_t i=j+1;i<n;++i)h+=r[i*m+j]*r[i*m+k];
      h*=tau;r[j*m+k]-=h;
      for(std::size_t i=j+1;i<n;++i)r[i*m+k]-=r[i*m+j]*h;
    }
    r[j*m+j]=diag;
  }
  Matrix root(product(m,m),0.);
  for(std::size_t i=0;i<std::min(n,m);++i)for(std::size_t j=i;j<m;++j)root[i*m+j]=scale*r[i*m+j];
  return root;
}

// Tile up to eight columns per surface traversal: the Gaussian pair coefficient
// is reused across the whole tile. Only offline construction uses this operator.
class SingleLayer {
  rc::Execution ex_;
  std::size_t n_;
  rc::Execution::Array<rc::Site> sites_;
public:
  std::size_t passes{};
  SingleLayer(rc::Execution ex,const std::vector<rc::Site>& sites)
      :ex_(ex),n_(sites.size()),sites_(ex.device,n_){sites_.upload(sites);}
  const rc::Site* sites(){return sites_.ptr();}
  Matrix apply(const Matrix& in,std::size_t cols) {
    Matrix out(product(n_,cols));
    const auto* sites=sites_.ptr();const auto n=n_;
    for(std::size_t start=0;start<cols;start+=lanes){
      const auto width=std::min(lanes,cols-start);
      Matrix input(n*width),output(n*width);
      for(std::size_t i=0;i<n;++i)std::copy_n(in.data()+i*cols+start,width,input.data()+i*width);
      rc::Execution::Array<double> dinput(ex_.device,ex_.device?input.size():0),doutput(ex_.device,ex_.device?output.size():0);
      if(ex_.device)dinput.upload(input);
      const double* v=ex_.device?dinput.ptr():input.data();
      double* w=ex_.device?doutput.ptr():output.data();
#ifdef LIBSOLVENT_HAS_KOKKOS
      ex_.each("cosmo_family_block_layer",n,KOKKOS_LAMBDA(std::size_t i){
#else
      ex_.each("cosmo_family_block_layer",n,[=](std::size_t i){
#endif
        const auto u=sites[i];
        double acc[lanes]={};
        for(std::size_t j=0;j<n;++j)if(i!=j){
          const auto s=sites[j];const double k=s.weight*rc::green(u,s);
          for(std::size_t l=0;l<width;++l)acc[l]+=k*v[j*width+l];
        }
        for(std::size_t l=0;l<width;++l)w[i*width+l]=v[i*width+l]+u.weight*acc[l];
      });
#ifdef LIBSOLVENT_HAS_KOKKOS
      if(ex_.device){
        auto mirror=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},doutput.d);
        std::copy_n(mirror.data(),output.size(),output.data());
      }
#endif
      for(std::size_t i=0;i<n;++i)std::copy_n(output.data()+i*width,width,out.data()+i*cols+start);
      ++passes;
    }
    return out;
  }
};
} // namespace

struct CosmoFamilyBuilder {
static CosmoResponseFamily build(const libsolvent::SolvationRequest& rq,
    const std::vector<libsolvent::Vec3>& sources,std::size_t m,const Matrix* weights,CosmoFamilyOptions opt) {
  using namespace libsolvent;
  if(rq.model!=ModelKind::COSMO || rq.continuum_cavity!=ContinuumCavity::SWIG ||
     rq.continuum_solver!=ContinuumSolver::MatrixFree || rq.derivatives!=DerivativeLevel::Energy ||
     !rq.electron_density.empty() || !rq.electrostatic_sources.empty() || !rq.reaction_potential_points.empty())
    throw std::invalid_argument("COSMO response needs an energy-only matrix-free SWIG cavity; specify all sources by position");
  if(sources.empty() || !(opt.target_width_eV>0.) || !std::isfinite(opt.target_width_eV) ||
     !(opt.overlap_scale>0.) || !std::isfinite(opt.overlap_scale))
    throw std::invalid_argument("provide source positions and positive finite family tolerance and overlap scale");
  for(const auto& v:sources)if(!std::isfinite(v.x)||!std::isfinite(v.y)||!std::isfinite(v.z))
    throw std::invalid_argument("nonfinite COSMO source position");
  if(weights && (m==0 || weights->size()!=product(sources.size(),m)))
    throw std::invalid_argument("source modes need one row of mode_count weights per point");
  if(weights)for(double w:*weights)if(!std::isfinite(w))
    throw std::invalid_argument("source-mode weights must be finite");
  validate_request(rq);validate_parallel_backend(rq.parallel);
  const auto active=rc::active_sites(swig_cavity_surface(rq));
  const auto n=active.size();
  const auto dielectric=std::max(1.,rq.solvent.dielectric);
  const double K=.5*14.3996454784255*(1.-1./dielectric)/(1.+rq.solvent.cosmo_dielectric_offset/dielectric);
  CosmoResponseFamily out;out.source_count=m;out.point_count=sources.size();out.active_points=n;
  if(K==0. || n==0){
    out.status=CosmoFamilyStatus::TargetReached;
    out.upper_matrix_eV=out.width_matrix_eV=out.width_root_=Matrix(product(m,m),0.);
    return out;
  }
  const rc::Execution ex{use_kokkos(rq.parallel)};
  SingleLayer layer(ex,active);double length_squared=0.;
  const double mu=rc::geometry_floor(ex,active,layer.sites(),opt.overlap_scale,length_squared);
  out.spectral_floor=mu;out.pair_passes=1; // includes the spectral-floor traversal
  if(!(mu>0.)){
    out.max_width_eV=std::numeric_limits<double>::infinity();
    return out;
  }
  Matrix B(product(n,m));
  for(std::size_t i=0;i<n;++i) {
    const auto& s=active[i];
    for(std::size_t j=0;j<sources.size();++j){
      const auto& z=sources[j];
      const auto d=detail::swig_distance(s.x-z.x,s.y-z.y,s.z-z.z);
      const double kernel=-s.weight*detail::swig_gaussian_core(s.width,d).potential;
      if(!weights) B[i*m+j]=kernel;
      else for(std::size_t k=0;k<m;++k)B[i*m+k]+=kernel*(*weights)[j*m+k];
    }
  }
  for(auto x:B)if(!std::isfinite(x))throw std::overflow_error("COSMO source pattern is not representable");
  Matrix X(B.size(),0.),R=B;
  std::vector<Matrix> basis,images;
  const auto cap=std::min(n,opt.max_rank);
  const double gram_budget=(mu/K)*opt.target_width_eV;
  bool exhausted=false;
  while(true){
    auto modes=libsolvent::detail::charge_space::symmetric_modes(gram(R,n,m),m);
    if(modes.ceiling<=gram_budget || basis.size()==cap || exhausted){
      // The window and the stopping decision must use the actual operator on X,
      // not the accumulated residual or the assumed orthogonality of the basis.
      if(!basis.empty()){
        const auto ax=layer.apply(X,m);
        for(std::size_t i=0;i<R.size();++i)R[i]=B[i]-ax[i];
      }
      modes=libsolvent::detail::charge_space::symmetric_modes(gram(R,n,m),m);
      out.max_width_eV=(K/mu)*modes.ceiling;
      if(out.max_width_eV<=opt.target_width_eV || basis.size()==cap || exhausted){
        out.status=out.max_width_eV<=opt.target_width_eV ? CosmoFamilyStatus::TargetReached :
                   exhausted ? CosmoFamilyStatus::SubspaceExhausted : CosmoFamilyStatus::RankLimit;
        break;
      }
    }
    // Expand in the worst unresolved *charge combinations*, not one unit
    // source at a time. Drop weak residual modes; revisit them after enrichment.
    const auto top=modes.values[modes.order.front()];
    std::size_t k=1;
    const auto limit=std::min({lanes,cap-basis.size(),m});
    while(k<limit && modes.values[modes.order[k]]>std::max(gram_budget,64*eps*top))++k;
    Matrix p(n*k,0.);
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<m;++j)for(std::size_t h=0;h<k;++h)
      p[i*k+h]+=R[i*m+j]*modes.vectors[j*m+modes.order[h]];
    const auto ap=layer.apply(p,k);
    const auto previous=basis.size();
    for(std::size_t h=0;h<k;++h){
      Matrix u(n),au(n);
      for(std::size_t i=0;i<n;++i){u[i]=p[i*k+h];au[i]=ap[i*k+h];}
      const double initial=dot(u,au);
      // Two-pass A-orthogonalization, also across columns in this block.
      for(int pass=0;pass<2;++pass)for(std::size_t j=0;j<basis.size();++j){
        const double c=dot(basis[j],au);
        for(std::size_t i=0;i<n;++i){u[i]-=c*basis[j][i];au[i]-=c*images[j][i];}
      }
      const double norm2=dot(u,au);
      if(!(norm2>eps*eps*std::max(0.,initial)))continue;
      const double inv=1./std::sqrt(norm2);
      for(std::size_t i=0;i<n;++i){u[i]*=inv;au[i]*=inv;}
      Matrix coeff(m,0.);
      for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<m;++j)coeff[j]+=u[i]*R[i*m+j];
      for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<m;++j){
        X[i*m+j]+=u[i]*coeff[j];R[i*m+j]-=au[i]*coeff[j];
      }
      basis.push_back(std::move(u));images.push_back(std::move(au));
    }
    exhausted=basis.size()==previous;
  }
  out.rank=basis.size();out.pair_passes+=layer.passes;
  out.width_root_=residual_root(R,n,m,std::sqrt(K/mu));
  out.width_matrix_eV=gram(out.width_root_,m,m);
  // U=K sym[X^T A X-2 X^T B]=-K sym[X^T(B+R)] holds for *any* trial map X.
  Matrix h(product(m,m),0.);
  for(std::size_t i=0;i<n;++i)for(std::size_t a=0;a<m;++a)for(std::size_t b=0;b<m;++b)
    h[a*m+b]+=X[i*m+a]*(B[i*m+b]+R[i*m+b]);
  out.upper_matrix_eV.resize(h.size());
  for(std::size_t a=0;a<m;++a)for(std::size_t b=0;b<m;++b)
    out.upper_matrix_eV[a*m+b]=-.5*K*(h[a*m+b]+h[b*m+a]);
  return out;
}

};

CosmoResponseFamily build_cosmo_response_family(const libsolvent::SolvationRequest& rq,
    const std::vector<libsolvent::Vec3>& positions,CosmoFamilyOptions opt) {
  return CosmoFamilyBuilder::build(rq,positions,positions.size(),nullptr,opt);
}
CosmoResponseFamily build_cosmo_response_family(const libsolvent::SolvationRequest& rq,
    const CosmoSourceModes& modes,CosmoFamilyOptions opt) {
  return CosmoFamilyBuilder::build(rq,modes.positions,modes.mode_count,&modes.weights,opt);
}
} // namespace SolventKernals::research
