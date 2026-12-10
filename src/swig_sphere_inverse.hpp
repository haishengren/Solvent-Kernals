// A single unit-sphere inverse is shared by every SWIG atom and both RHS.
#pragma once
#include "libsolvent/swig.hpp"
#include <cmath>
#include <stdexcept>
#include <vector>
#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#include <KokkosBlas3_gemm.hpp>
#endif

namespace libsolvent::detail {
inline constexpr std::size_t swig_sphere_size = 302;
// Row-major C^{-1}, C the unit-diagonal Gaussian Gram of a fully exposed sphere.
// This host table has no dependence on Kokkos lifetime or execution space.
const std::vector<double>& swig_unit_inverse();

template<class Pair>
class SwigSphereInverse {
  static constexpr std::size_t p = swig_sphere_size;
  const bool device_;
  std::vector<std::size_t> index_;
  std::vector<double> weight_;
  std::vector<Pair> buffer_;
#ifdef LIBSOLVENT_HAS_KOKKOS
  using Matrix = Kokkos::View<double**,Kokkos::LayoutLeft>;
  using Policy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,Kokkos::IndexType<std::size_t>>;
  Kokkos::View<std::size_t*> index_d_;
  Kokkos::View<double*> weight_d_;
  Matrix inverse_, pack_, product_;
#endif
public:
  SwigSphereInverse(const SwigSurface& surface, bool device) : device_(device) {
    const auto n=surface.points.size();
    if(n%p || n/p!=surface.atom_count) throw std::invalid_argument("SWIG sphere inverse requires complete 302-point atom blocks");
    index_.resize(n); weight_.resize(n);
    std::size_t active=0;
    for(std::size_t i=0;i<n;++i) {
      const auto& s=surface.points[i];
      if(s.atom_index!=i/p) throw std::invalid_argument("SWIG sphere inverse: unexpected atom ordering");
      weight_[i]=std::sqrt(s.exposure);
      if(s.exposure>0) index_[i]=active++;
    }
    const auto& h=swig_unit_inverse();
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(device_) {
      index_d_=decltype(index_d_)("swig_sphere_active_index",n);
      weight_d_=decltype(weight_d_)("swig_sphere_sqrt_exposure",n);
      auto mi=Kokkos::create_mirror_view(index_d_); auto mw=Kokkos::create_mirror_view(weight_d_);
      for(std::size_t i=0;i<n;++i){mi(i)=index_[i];mw(i)=weight_[i];}
      Kokkos::deep_copy(index_d_,mi); Kokkos::deep_copy(weight_d_,mw);
      inverse_=Matrix("swig_sphere_universal_inverse",p,p);
      auto mh=Kokkos::create_mirror_view(inverse_);
      for(std::size_t j=0;j<p;++j)for(std::size_t i=0;i<p;++i) mh(i,j)=h[i*p+j];
      Kokkos::deep_copy(inverse_,mh);
      pack_=Matrix("swig_sphere_rhs",p,2*(n/p)); product_=Matrix("swig_sphere_result",p,2*(n/p));
      return;
    }
#else
    (void)h;
    if(device_) throw std::invalid_argument("SWIG device preconditioner requires Kokkos");
#endif
    buffer_.resize(n);
  }
  void apply(const Pair* r, Pair* z) {
    const auto n=index_.size();
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(device_) {
      auto active=index_d_; auto w=weight_d_; auto in=pack_; auto out=product_;
      Kokkos::parallel_for("swig_sphere_pack",Policy(0,n),KOKKOS_LAMBDA(std::size_t i){
        const auto a=i/p, k=i%p; const double f=w(i);
        in(k,2*a)=f>0 ? f*r[active(i)].a : 0.; in(k,2*a+1)=f>0 ? f*r[active(i)].b : 0.;
      });
      KokkosBlas::gemm("N","N",1.,inverse_,in,0.,out);
      Kokkos::parallel_for("swig_sphere_scatter",Policy(0,n),KOKKOS_LAMBDA(std::size_t i){
        const double f=w(i); if(f==0) return;
        const auto a=i/p,k=i%p,j=active(i);const double rem=1.-f*f;
        z[j]={rem*r[j].a+f*out(k,2*a),rem*r[j].b+f*out(k,2*a+1)};
      });
      return;
    }
#endif
    const auto& h=swig_unit_inverse();
    for(std::size_t i=0;i<n;++i) {
      const double f=weight_[i];
      buffer_[i]=f>0 ? Pair{f*r[index_[i]].a,f*r[index_[i]].b} : Pair{};
    }
    for(std::size_t i=0;i<n;++i) {
      const double f=weight_[i]; if(f==0) continue;
      double a=0,b=0; const auto* row=h.data()+(i%p)*p; const auto* v=buffer_.data()+(i/p)*p;
      for(std::size_t k=0;k<p;++k){a+=row[k]*v[k].a;b+=row[k]*v[k].b;}
      const auto j=index_[i]; const double rem=1.-f*f;
      z[j]={rem*r[j].a+f*a,rem*r[j].b+f*b};
    }
  }
};
} // namespace libsolvent::detail
