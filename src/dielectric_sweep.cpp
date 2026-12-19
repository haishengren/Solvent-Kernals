#include <SolventKernals/DielectricSweep.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
namespace SolventKernals::research {
namespace {
using V=DielectricSweep::Vector;
void check(bool ok,const char* msg){if(!ok)throw std::invalid_argument(msg);}
bool finite(const V& v){return std::all_of(v.begin(),v.end(),[](double x){return std::isfinite(x);});}
double dot(const V& a,const V& b){return std::inner_product(a.begin(),a.end(),b.begin(),0.);}
constexpr double max_res=1e-7;
}
DielectricSweep::DielectricSweep(V h,V z,double tail,double conductor)
 :h_(std::move(h)),z_(std::move(z)),tail_(tail),conductor_(conductor){
  const auto n=order();
  check((!n?h_.empty():h_.size()/n==n && h_.size()%n==0) && finite(h_) && finite(z_) &&
        std::isfinite(tail) && tail>=0. && std::isfinite(conductor),"Invalid dielectric projection");
  for(std::size_t i=2;i<n;++i)for(std::size_t j=0;j<i-1;++j)
    check(h_[i*n+j]==0.,"Expected upper Hessenberg dielectric operator");
  const auto at=shifted(1.);
  check(at.relative_boundary_residual<=max_res && std::abs(at.kcal_mol-conductor)<=1e-5+1e-10*std::abs(conductor),
        "Dielectric projection does not recover the independent conductor work");
}
DielectricWork DielectricSweep::shifted(double f)const{
  const auto n=order();if(!n || f==0.)return {0.,0.};
  V a(h_);for(auto& u:a)u*=-f;for(std::size_t i=0;i<n;++i)a[i*n+i]+=1.;
  V y(n,0.);y[0]=1.;
  // Pivoted upper-Hessenberg elimination: at most one row below each pivot.
  for(std::size_t i=0;i<n;++i){
    if(i+1<n && std::abs(a[(i+1)*n+i])>std::abs(a[i*n+i])){
      for(std::size_t j=i;j<n;++j)std::swap(a[i*n+j],a[(i+1)*n+j]);
      std::swap(y[i],y[i+1]);
    }
    if(std::abs(a[i*n+i])<=std::numeric_limits<double>::min())throw std::runtime_error("Singular shifted dielectric equation");
    if(i+1<n){
      auto m=a[(i+1)*n+i]/a[i*n+i];for(std::size_t j=i+1;j<n;++j)a[(i+1)*n+j]-=m*a[i*n+j];
      y[i+1]-=m*y[i];
    }
  }
  for(std::size_t i=n;i-->0;){
    for(std::size_t j=i+1;j<n;++j)y[i]-=a[i*n+j]*y[j];
    y[i]/=a[i*n+i];
  }
  const double r=std::abs(f*tail_*y.back()),e=f*dot(z_,y);
  if(!std::isfinite(e)||!std::isfinite(r)||r>max_res)throw std::runtime_error("Unresolved shifted dielectric response");
  return {e,r};
}
DielectricWork DielectricSweep::evaluate(double eps)const{
  check(eps>=1.,"Relative permittivity must be at least one");
  if(std::isinf(eps))return {conductor_,0.}; // independently supplied exact conductor boundary solution
  return shifted((eps-1.)/(eps+1.));
}
DielectricSweep DielectricSweep::prepare(const V& pot,const V& charge,const BoundaryAction& apply,std::size_t cap){
  const auto n=pot.size();
  check(n && n==charge.size() && finite(pot) && finite(charge) && apply && cap,"Invalid neutral surface source");
  double mag=0.;for(double q:charge)mag+=std::abs(q);
  check(std::abs(std::accumulate(charge.begin(),charge.end(),0.))<=1e-9*(1+mag),"Conductor charges must be neutral");
  auto act=[&](const V& v){auto mv=apply(v);check(mv.size()==n && finite(mv),"Invalid boundary action");return mv;};
  const double ec=.5*dot(charge,pot);V b=act(pot);
  for(std::size_t i=0;i<n;++i)b[i]=pot[i]-b[i];
  const double norm=std::sqrt(dot(b,b));if(norm==0.)return {{},{},0.,ec};
  for(auto& v:b)v/=norm;
  std::vector<V> basis;basis.push_back(std::move(b));cap=std::min(cap,n);V H(cap*cap,0.),z;
  for(std::size_t j=0;j<cap;++j){
    auto v=act(basis[j]);z.push_back(.5*norm*dot(charge,basis[j]));
    for(int pass=0;pass<2;++pass)for(std::size_t i=0;i<=j;++i){
      auto w=dot(v,basis[i]);H[i*cap+j]+=w;for(std::size_t k=0;k<n;++k)v[k]-=w*basis[i][k];
    }
    auto h=std::sqrt(dot(v,v));auto k=j+1;
    if(k==cap||h<=2e-14||(k>=6 && k%2==0)){
      V proj(k*k);for(std::size_t i=0;i<k;++i)std::copy_n(H.begin()+i*cap,k,proj.begin()+i*k);
      // A partial projection may legitimately miss the conductor or its residual.
      try{return {std::move(proj),z,h,ec};}
      catch(const std::invalid_argument&){if(k==cap||h<=2e-14)throw;}
      catch(const std::runtime_error&){if(k==cap||h<=2e-14)throw;}
    }
    H[k*cap+j]=h;for(auto& t:v)t/=h;basis.push_back(std::move(v));
  }
  throw std::runtime_error("Unresolved dielectric projection");
}
}
