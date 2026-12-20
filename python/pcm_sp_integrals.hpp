#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <vector>

// Fixed-geometry Gaussian probe integrals for contracted S and shared-exponent
// SP shells. All distances are in bohr. No distance or density screening.
namespace pcm_sp {
using Point = std::array<double,3>;
struct Shell {
  Point center;
  int s, p; // first AO of each kind; -1 if there is no p triplet
  std::vector<double> exponent, cs, cp;
};

template<int L> inline void boys(double t, double& f0, double& f1, double& f2) {
  // F_m(t) = integral_0^1 u^(2m) exp(-tu^2) du. At small t use the
  // positive downward recurrence; for t<1 the omitted term at m=2 is
  // bounded by 2^18/(5*7*...*41). No division by t at coincidence.
  if (t < 1.) {
    const double e=std::exp(-t);
    f2=0.;
    for(int m=19;m>=2;--m) f2=(e+2*t*f2)/(2*m+1);
    f1=(e+2*t*f2)/3;
    f0=e+2*t*f1;
  } else {
    const double u=std::sqrt(t);
    f0=(std::sqrt(std::numbers::pi)/2)/u;
    // The omitted upper tail at t>=48 is below binary64 roundoff for m<=2.
    if(t<48.) f0*=std::erf(u);
    if constexpr(L>0) {
      const double e=t<48. ? std::exp(-t) : 0.;
      f1=(f0-e)*(.5/t);
      if constexpr(L>1) f2=(3*f1-e)*(.5/t);
    }
  }
}

template<bool P, bool Q, bool PointProbe>
void pair(const Shell& a, const Shell& b, const double* xyz, const double* zeta2,
          std::size_t n, double* out) {
  constexpr int na=P?4:1, nb=Q?4:1;
  double* row[na][nb];
  for(int i=0;i<na;++i) for(int j=0;j<nb;++j) {
    std::size_t l=i ? a.p+i-1 : a.s, r=j ? b.p+j-1 : b.s;
    if(l<r) std::swap(l,r);
    row[i][j]=out+n*(l*(l+1)/2+r);
  }
  const bool same=&a==&b;
  Point ab;
  double rr=0;
  for(int k=0;k<3;++k){
    ab[k]=a.center[k]-b.center[k];
    rr+=ab[k]*ab[k];
  }
  for(std::size_t i=0;i<a.exponent.size();++i)
    for(std::size_t j=0;j<b.exponent.size();++j) {
      const double x=a.exponent[i], y=b.exponent[j], p=x+y, inv=1./p;
      const double pref=2*std::numbers::pi*inv*std::exp(-x*y*inv*rr);
      if(pref==0.) continue;
      const double ss=pref*a.cs[i]*b.cs[j];
      const double ps=P ? pref*a.cp[i]*b.cs[j] : 0.;
      const double sp=Q ? pref*a.cs[i]*b.cp[j] : 0.;
      const double pp=P&&Q ? pref*a.cp[i]*b.cp[j] : 0.;
      Point center,pa,pb;
      for(int k=0;k<3;++k) {
        pa[k]=-y*inv*ab[k]; pb[k]=x*inv*ab[k];
        center[k]=a.center[k]+pa[k];
      }
      for(std::size_t u=0;u<n;++u) {
        // Point collocation is the analytic limit of the Gaussian probe.
        const double h=PointProbe ? 1. : zeta2[u]/(p+zeta2[u]);
        const Point d{center[0]-xyz[3*u],center[1]-xyz[3*u+1],center[2]-xyz[3*u+2]};
        const double t=p*h*(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
        double f0,f1=0.,f2=0.;
        boys<P+Q>(t,f0,f1,f2);
        const double root=std::sqrt(h);
        f0*=root;
        row[0][0][u]+=ss*f0;
        if constexpr(P||Q) f1*=root*h;
        if constexpr(P) for(int k=0;k<3;++k) row[k+1][0][u]+=ps*(pa[k]*f0-d[k]*f1);
        if constexpr(Q) if(!same) for(int k=0;k<3;++k) row[0][k+1][u]+=sp*(pb[k]*f0-d[k]*f1);
        if constexpr(P&&Q) {
          f2*=root*h*h;
          const double diag=.5*inv*(f0-f1);
          for(int k=0;k<3;++k) {
            const double v=pa[k]*f0-d[k]*f1, w=d[k]*f2-pa[k]*f1;
            for(int l=0;l<(same?k+1:3);++l)
              row[k+1][l+1][u]+=pp*(v*pb[l]+w*d[l]+(k==l?diag:0.));
          }
        }
      }
    }
}
} // namespace pcm_sp
