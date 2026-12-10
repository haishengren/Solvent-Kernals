#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace libsolvent::detail::charge_space {
using Matrix=std::vector<double>;
struct Modes {
  Matrix vectors,values;
  std::vector<std::size_t> order;
  double ceiling{},floor{std::numeric_limits<double>::infinity()};
};
// Jacobi only on the small source-space Gram. The row-sum bound of the
// rotated matrix remains valid even if some off-diagonal entries survive.
inline Modes symmetric_modes(Matrix a,std::size_t m) {
  Modes out{Matrix(a.size(),0.),Matrix(m),std::vector<std::size_t>(m)};
  double scale=0.;for(const auto v:a)scale=std::max(scale,std::abs(v));
  for(std::size_t i=0;i<m;++i){out.vectors[i*m+i]=1.;}
  for(unsigned sweep=0;sweep<48;++sweep) {
    bool changed=false;
    for(std::size_t p=0;p<m;++p) for(std::size_t q=p+1;q<m;++q) {
      const double off=a[p*m+q];
      if(std::abs(off)<=4*std::numeric_limits<double>::epsilon()*scale) continue;
      changed=true;
      const double delta=.5*(a[q*m+q]-a[p*m+p]);
      const double t=off/(delta+std::copysign(std::hypot(delta,off),delta));
      const double c=1./std::hypot(1.,t),s=t*c;
      a[p*m+p]-=t*off;a[q*m+q]+=t*off;a[p*m+q]=a[q*m+p]=0.;
      for(std::size_t k=0;k<m;++k) {
        if(k!=p && k!=q){
          const double x=a[k*m+p],y=a[k*m+q];
          a[k*m+p]=a[p*m+k]=c*x-s*y;a[k*m+q]=a[q*m+k]=s*x+c*y;
        }
        auto& x=out.vectors[k*m+p];auto& y=out.vectors[k*m+q];
        const double old=x;x=c*old-s*y;y=s*old+c*y;
      }
    }
    if(!changed)break;
  }
  for(std::size_t i=0;i<m;++i){
    out.values[i]=a[i*m+i];double off=0.;
    for(std::size_t j=0;j<m;++j) if(i!=j)off+=std::abs(a[i*m+j]);
    out.ceiling=std::max(out.ceiling,out.values[i]+off);
    out.floor=std::min(out.floor,out.values[i]-off);
  }
  std::iota(out.order.begin(),out.order.end(),0);
  std::stable_sort(out.order.begin(),out.order.end(),[&](auto i,auto j){return out.values[i]>out.values[j];});
  return out;
}

} // namespace libsolvent::detail::charge_space
