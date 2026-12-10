#pragma once
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstddef>

namespace libsolvent::detail {
// On the fixed periodic grid, the OZ convolution commutes with translations:
// (T c, T h) is an exact response pair. Centered differences also annihilate
// the constant k=0 correction. Basis amplitudes are fitted at the NEW potential.
struct OzStencilBasis {
  const double *c0, *g0, *cp, *gp;
  std::size_t n, stride;
  double inverse_displacement_cells;
  bool minus;
  struct Point {
    double c, g, dc[3], dg[3];
  };
  KOKKOS_INLINE_FUNCTION Point at(std::size_t i) const {
    const auto a = (i / stride) % n;
    const auto j = a + 1 == n ? i - (n - 1)*stride : i + stride;
    const auto k = a == 0 ? i + (n - 1)*stride : i - stride;
    Point p{};
    p.c = c0[i]; p.g = g0[i];
    p.dc[0] = 0.5*(c0[j]-c0[k]);  p.dg[0] = 0.5*(g0[j]-g0[k]);
    p.dc[1] = 0.5*(c0[j]+c0[k])-p.c;  p.dg[1] = 0.5*(g0[j]+g0[k])-p.g;
    if (minus) {
      const double vc = cp[i]-p.c, vg = gp[i]-p.g;
      p.dc[2] = vc*inverse_displacement_cells;
      p.dg[2] = vg*inverse_displacement_cells;
      p.c -= vc; p.g -= vg;
    }
    return p;
  }
};

struct OzStencilGram {
  double gram[6], rhs[3], defect;
};
// F(c)=f(b+gamma)-gamma-c, Jv=(f'-1)*delta_gamma-delta_c.
// Gram and RHS are for the actual target-geometry closure, not old DIIS errors.
struct OzStencilFit {
  using value_type = OzStencilGram;
  OzStencilBasis basis;
  const double *potential;
  double thermal;
  bool hnc;
  KOKKOS_INLINE_FUNCTION void init(value_type &v) const { v = {}; }
  KOKKOS_INLINE_FUNCTION void join(value_type &v, const value_type &s) const {
    for(int i=0;i<6;++i) v.gram[i]+=s.gram[i];
    for(int i=0;i<3;++i) v.rhs[i]+=s.rhs[i];
    if(s.defect>v.defect) v.defect=s.defect;
  }
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, value_type &out) const {
    const auto p=basis.at(i);
    const double b=-potential[i]/thermal, t=b+p.g;
    const bool exponential=hnc || t<0.;
    const double slope=exponential ? Kokkos::expm1(t) : 0.;
    const double r=(exponential ? slope-p.g : b)-p.c;
    const int m=basis.minus ? 3 : 2;
    double j[3];
    for(int a=0;a<m;++a) {
      j[a]=slope*p.dg[a]-p.dc[a];
      out.rhs[a]-=r*j[a];
      for(int k=0;k<=a;++k) out.gram[a*(a+1)/2+k]+=j[a]*j[k];
    }
    const double d=Kokkos::fabs(r);
    if(d>out.defect)out.defect=d;
  }
};

struct OzStencilCoefficients { double x[3]{}; };
// Three scale-comparable translation/curvature/secant directions. A relative
// ridge bounds nearly dependent directions; actual, not predicted, defect
// decides whether the projected point is used.
inline bool fit_oz_stencil(const OzStencilGram &f, int m, OzStencilCoefficients &w) {
  double a[3][3]{}, b[3]{};
  double scale=0.;
  for(int i=0;i<m;++i) {
    b[i]=f.rhs[i];
    for(int j=0;j<=i;++j)a[j][i]=a[i][j]=f.gram[i*(i+1)/2+j];
    scale=std::max(scale,a[i][i]);
  }
  if(!(scale>0.) || !std::isfinite(scale)) return false;
  for(int i=0;i<m;++i)a[i][i]+=1e-12*scale;
  for(int k=0;k<m;++k) {
    if(!(a[k][k]>0.) || !std::isfinite(a[k][k]))return false;
    for(int i=k+1;i<m;++i) {
      const double ratio=a[i][k]/a[k][k];
      b[i]-=ratio*b[k];
      for(int j=k+1;j<m;++j)a[i][j]-=ratio*a[k][j];
    }
  }
  for(int k=m-1;k>=0;--k) {
    for(int j=k+1;j<m;++j)b[k]-=a[k][j]*w.x[j];
    w.x[k]=b[k]/a[k][k];
    if(!std::isfinite(w.x[k]))return false;
  }
  return true;
}

// Check the nonlinear defect of the projected affine response pair, while
// preparing its pointwise Picard update. Both operations use no FFT.
struct OzStencilTrial {
  OzStencilFit fit;
  OzStencilCoefficients weights;
  const double *long_range;
  double *c_next;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double &worst) const {
    auto p=fit.basis.at(i);
    const int m=fit.basis.minus ? 3 : 2;
    for(int j=0;j<m;++j){
      p.c+=weights.x[j]*p.dc[j]; p.g+=weights.x[j]*p.dg[j];
    }
    const double b=-fit.potential[i]/fit.thermal, t=b+p.g;
    const double direct=(fit.hnc || t<0.) ? Kokkos::expm1(t)-p.g : b;
    const double defect=direct-p.c;
    const double norm=Kokkos::isfinite(defect) ? Kokkos::fabs(defect)
                      : std::numeric_limits<double>::infinity();
    if(norm>worst)worst=norm;
    c_next[i]=direct-(long_range ? long_range[i] : 0.);
  }
};
} // namespace libsolvent::detail
