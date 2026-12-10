#include "swig_matrix_free.hpp"
#include "swig_gaussian_kernel.hpp"
#include "continuum_krylov.hpp"
#include "continuum_device_gmres.hpp"
#include "swig_reciprocal_cg.hpp"
#include "continuum_calibration_internal.hpp"
#include "mpi_swig_surface.hpp"
#include "libsolvent/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libsolvent::detail {
namespace {
constexpr double pi=3.1415926535897932384626433832795;
constexpr double self_factor=0.79788456080286535587989211986876;
constexpr double coulomb_prefactor=14.3996454784255;
enum class Action { Single, Double, Dielectric };

struct LocalVector {
  std::vector<double> host;
#ifdef LIBSOLVENT_HAS_KOKKOS
  BoundaryDeviceVector device;
#endif
};

double entry(const SwigSurfacePoint& a, const SwigSurfacePoint& b,
             bool diagonal, Action action) {
  if (diagonal) {
    const double self=a.gaussian_exponent*self_factor;
    return action==Action::Single ? self : -self*a.base_area*a.exposure/(2.0*a.radius);
  }
  const double dx=a.position.x-b.position.x,dy=a.position.y-b.position.y,dz=a.position.z-b.position.z;
  const auto k=swig_action_coefficient(swig_combined_exponent(a.gaussian_exponent,b.gaussian_exponent),
                                       swig_distance(dx,dy,dz),action==Action::Single);
  return action==Action::Single ? k*b.exposure
      : k*(dx*b.normal.x+dy*b.normal.y+dz*b.normal.z)*b.base_area*b.exposure;
}

#ifdef LIBSOLVENT_HAS_KOKKOS
struct DeviceData {
  Kokkos::View<double*[10],Kokkos::LayoutLeft> points;
  Kokkos::View<double*[4],Kokkos::LayoutLeft> sources;
  Kokkos::View<double*[3],Kokkos::LayoutLeft> queries,point_gradient,derivative_values;
  Kokkos::View<double*[6],Kokkos::LayoutLeft> state;
  Kokkos::View<std::size_t*> owners,atom_point_offsets,atom_points,derivative_offsets,derivative_points;
  BoundaryDeviceVector global_input,chi;
  decltype(Kokkos::create_mirror_view(global_input)) host_global,host_local;

  DeviceData(const SwigSurface& s,const std::vector<ChargeSource>& src,
             const SolvationRequest& request,RangeTile tile,bool gradient,bool queries_enabled=true)
      :points("swig_points",s.points.size()),sources("swig_sources",src.size()),
       queries("swig_queries",queries_enabled?request.reaction_potential_points.size():0),
       owners("swig_owners",s.points.size()),global_input("swig_global_input",s.points.size()),
       host_global(Kokkos::create_mirror_view(global_input)),
       host_local(Kokkos::create_mirror_view(BoundaryDeviceVector("swig_local_mirror",tile.count))) {
    auto hp=Kokkos::create_mirror_view(points);
    auto ho=Kokkos::create_mirror_view(owners);
    for(std::size_t i=0;i<s.points.size();++i) {
      const auto& p=s.points[i];
      hp(i,0)=p.position.x;hp(i,1)=p.position.y;hp(i,2)=p.position.z;
      hp(i,3)=p.normal.x;hp(i,4)=p.normal.y;hp(i,5)=p.normal.z;
      hp(i,6)=p.radius;hp(i,7)=p.base_area;hp(i,8)=p.exposure;hp(i,9)=p.gaussian_exponent;
      ho(i)=p.atom_index;
    }
    auto hs=Kokkos::create_mirror_view(sources);
    for(std::size_t i=0;i<src.size();++i) {
      hs(i,0)=src[i].position.x;hs(i,1)=src[i].position.y;hs(i,2)=src[i].position.z;hs(i,3)=src[i].charge;
    }
    auto hq=Kokkos::create_mirror_view(queries);
    for(std::size_t i=0;i<queries.extent(0);++i) {
      hq(i,0)=request.reaction_potential_points[i].x;
      hq(i,1)=request.reaction_potential_points[i].y;
      hq(i,2)=request.reaction_potential_points[i].z;
    }
    Kokkos::deep_copy(points,hp);Kokkos::deep_copy(owners,ho);
    Kokkos::deep_copy(sources,hs);Kokkos::deep_copy(queries,hq);
    if(gradient) {
      state=decltype(state)("swig_global_state",s.points.size());
      point_gradient=decltype(point_gradient)("swig_point_gradient",tile.count);
      chi=BoundaryDeviceVector("swig_exposure_response",tile.count);
      const std::size_t atoms=s.atom_count;
      std::vector<std::vector<std::size_t>> point_lists(atoms);
      struct Term {std::size_t local;double x,y,z;};
      std::vector<std::vector<Term>> term_lists(atoms);
      for(std::size_t l=0;l<tile.count;++l)point_lists[s.points[tile.begin+l].atom_index].push_back(l);
      for(const auto& t:s.exposure_derivatives) {
        if(t.point_index<tile.begin || t.point_index-tile.begin>=tile.count || t.other_atom>=atoms)
          throw std::invalid_argument("SWIG derivative is outside its point-owner partition");
        const std::size_t l=t.point_index-tile.begin,owner=s.points[t.point_index].atom_index;
        term_lists[owner].push_back({l,t.derivative.x,t.derivative.y,t.derivative.z});
        term_lists[t.other_atom].push_back({l,-t.derivative.x,-t.derivative.y,-t.derivative.z});
      }
      if(s.exposure_derivatives.size()>std::numeric_limits<std::size_t>::max()/2)
        throw std::length_error("SWIG derivative CSR size overflows");
      const std::size_t terms=2*s.exposure_derivatives.size();
      atom_point_offsets=decltype(atom_point_offsets)("swig_atom_point_offsets",atoms+1);
      atom_points=decltype(atom_points)("swig_atom_points",tile.count);
      derivative_offsets=decltype(derivative_offsets)("swig_derivative_offsets",atoms+1);
      derivative_points=decltype(derivative_points)("swig_derivative_points",terms);
      derivative_values=decltype(derivative_values)("swig_derivative_values",terms);
      auto ap=Kokkos::create_mirror_view(atom_point_offsets),ai=Kokkos::create_mirror_view(atom_points);
      auto dp=Kokkos::create_mirror_view(derivative_offsets),di=Kokkos::create_mirror_view(derivative_points);
      auto dv=Kokkos::create_mirror_view(derivative_values);
      std::size_t ppos=0,tpos=0;
      for(std::size_t a=0;a<atoms;++a) {
        ap(a)=ppos;dp(a)=tpos;
        for(auto l:point_lists[a])ai(ppos++)=l;
        for(const auto& t:term_lists[a]) {
          di(tpos)=t.local;dv(tpos,0)=t.x;dv(tpos,1)=t.y;dv(tpos,2)=t.z;++tpos;
        }
      }
      ap(atoms)=ppos;dp(atoms)=tpos;
      Kokkos::deep_copy(atom_point_offsets,ap);Kokkos::deep_copy(atom_points,ai);
      Kokkos::deep_copy(derivative_offsets,dp);Kokkos::deep_copy(derivative_points,di);
      Kokkos::deep_copy(derivative_values,dv);
    }
  }
};

void prepare_swig_device_diagonals(
    const DeviceData& device, BoundaryDeviceVector potential,
    BoundaryDeviceVector single_diagonal,
    BoundaryDeviceVector dielectric_diagonal, std::size_t begin,
    std::size_t count, double f) {
  const auto p = device.points;
  const auto src = device.sources;
  const double pi_value = 3.1415926535897932384626433832795;
  Kokkos::parallel_for("swig_potential_diagonals", BoundaryDevicePolicy(0, count),
      KOKKOS_LAMBDA(std::size_t l) {
        const std::size_t i = begin + l;
        const double self = p(i, 9) * self_factor;
        single_diagonal(l) = self;
        dielectric_diagonal(l) =
            1.0 + f * self * p(i, 7) * p(i, 8) /
                (4.0 * pi_value * p(i, 6));
        double value = 0.0;
        for (std::size_t a = 0; a < src.extent(0); ++a)
          value += src(a, 3) * swig_gaussian_core(
              p(i, 9), swig_distance(p(i, 0) - src(a, 0),
                                     p(i, 1) - src(a, 1),
                                     p(i, 2) - src(a, 2)))
                       .potential;
        potential(l) = value;
      });
}
#endif

class Boundary {
public:
  SwigSurface surface;
  std::vector<ChargeSource> sources;
  const BoundaryDistribution& distribution;
  bool device_enabled;
  LocalVector potential,single_diagonal,dielectric_diagonal;
#ifdef LIBSOLVENT_HAS_KOKKOS
  std::unique_ptr<DeviceData> device;
  bool direct{false};
#endif
  Boundary(const SolvationRequest& request,SwigSurface s,const BoundaryDistribution& d,
           bool gradient,double f,bool calibration=false):surface(std::move(s)),distribution(d),device_enabled(use_kokkos(request.parallel)) {
    sources.reserve(electrostatic_source_count(request));
    for_each_electrostatic_source(request,[&](const Vec3& p,double q){sources.push_back({p,q});});
    potential=allocate("swig_potential");single_diagonal=allocate("swig_single_diagonal");
    dielectric_diagonal=allocate("swig_dielectric_diagonal");
    const auto tile=d.tile();
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(device_enabled) {
      direct=use_device_direct_mpi(request.parallel);
      device=std::make_unique<DeviceData>(surface,sources,request,tile,gradient,!calibration);
      const std::size_t begin=tile.begin;
      prepare_swig_device_diagonals(*device, potential.device,
                                    single_diagonal.device,
                                    dielectric_diagonal.device, begin,
                                    tile.count, f);
      Kokkos::fence("swig preparation complete");
      return;
    }
#endif
    for(std::size_t l=0;l<tile.count;++l) {
      const auto& p=surface.points[tile.begin+l];
      const double self=p.gaussian_exponent*self_factor;
      single_diagonal.host[l]=self;
      dielectric_diagonal.host[l]=1.0+f*self*p.base_area*p.exposure/(4.0*pi*p.radius);
      for(const auto& src:sources)
        potential.host[l]+=src.charge*gaussian_coulomb_kernel(p.gaussian_exponent,
          swig_distance(p.position.x-src.position.x,p.position.y-src.position.y,p.position.z-src.position.z)).potential;
    }
  }
  LocalVector allocate(const char* label) const {
    LocalVector v;
    (void)label;
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(device_enabled)v.device=BoundaryDeviceVector(label,distribution.tile().count);
    else
#endif
      v.host.resize(distribution.tile().count);
    return v;
  }
  std::vector<double> apply_host(const std::vector<double>& local,Action action,bool transpose,double f) const {
    const auto& x=distribution.gather(local);
    std::vector<double> output;
    distribution.phase("SWIG host matrix action failed",[&] {
      const auto tile=distribution.tile();output.resize(tile.count);
      distribution.measure_operator([&]{apply_host_rows(x,output,tile,action,transpose,f);});
    });
    return output;
  }
  LIBSOLVENT_BOUNDARY_NOINLINE void apply_host_rows(const std::vector<double>& x,
      std::vector<double>& output,RangeTile rows,Action action,bool transpose,double f) const {
    for(std::size_t l=0;l<rows.count;++l) {
      const std::size_t i=rows.begin+l;double value=0.0;
      const auto& p=surface.points;
      // The exposure multiplies the source column, except for the single-layer
      // self term. The transpose turns a buried column into a diagonal-only row.
      if(transpose && p[i].exposure==0.0) {
        value=action==Action::Single ? p[i].gaussian_exponent*self_factor*x[i] : 0.0;
      } else {
        for(std::size_t j=0;j<p.size();++j) {
          if(!transpose && i!=j && p[j].exposure==0.0)continue;
          value+=entry(p[transpose?j:i],p[transpose?i:j],i==j,action)*x[j];
        }
      }
      output[l]=action==Action::Dielectric?x[i]-f*value/(2.0*pi):value;
      if(!std::isfinite(output[l]))throw std::overflow_error("SWIG matrix action overflow");
    }
  }
#ifdef LIBSOLVENT_HAS_KOKKOS
  void apply_device(BoundaryDeviceVector local,BoundaryDeviceVector output,Action action,bool transpose,double f) const {
    const auto x=distribution.gather_device(local,device->global_input,device->host_local,device->host_global,direct);
    distribution.phase("SWIG device matrix action failed",[&] {
      distribution.measure_operator([&]{apply_device_rows(x,output,distribution.tile(),action,transpose,f);});
    });
  }
  void apply_device_rows(BoundaryDeviceVector x,BoundaryDeviceVector output,RangeTile tile,
      Action action,bool transpose,double f) const {
      const auto p=device->points;
      const std::size_t begin=tile.begin,n=surface.points.size();const int which=static_cast<int>(action);
      Kokkos::parallel_for("swig_boundary_action",BoundaryDevicePolicy(0,tile.count),
        KOKKOS_LAMBDA(std::size_t l) {
          const std::size_t i=begin+l;double value=0.0;
          if(transpose && p(i,8)==0.0) {
            value=which==static_cast<int>(Action::Single)?p(i,9)*self_factor*x(i):0.0;
          } else for(std::size_t j=0;j<n;++j) {
            if(!transpose && i!=j && p(j,8)==0.0)continue;
            const std::size_t a=transpose?j:i,b=transpose?i:j;double k;
            if(i==j) {
              const double self=p(i,9)*self_factor;
              k=which==static_cast<int>(Action::Single)?self:-self*p(i,7)*p(i,8)/(2.0*p(i,6));
            } else {
              const double dx=p(a,0)-p(b,0),dy=p(a,1)-p(b,1),dz=p(a,2)-p(b,2);
              const bool single=which==static_cast<int>(Action::Single);
              const double g=swig_action_coefficient(swig_combined_exponent(p(a,9),p(b,9)),
                                                      swig_distance(dx,dy,dz),single);
              k=single?g*p(b,8):
                g*(dx*p(b,3)+dy*p(b,4)+dz*p(b,5))*p(b,7)*p(b,8);
            }
            value+=k*x(j);
          }
          output(l)=which==static_cast<int>(Action::Dielectric)?x(i)-f*value/(2.0*pi):value;
        });
      Kokkos::fence("swig matrix action complete");
  }
#endif
  LocalVector apply(const LocalVector& input,Action action,bool transpose,double f) const {
    LocalVector output;
    distribution.phase("SWIG action output allocation failed",[&]{output=allocate("swig_action_output");});
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(device_enabled)apply_device(input.device,output.device,action,transpose,f);
    else
#endif
      output.host=apply_host(input.host,action,transpose,f);
    return output;
  }
};

// Full state columns are V,y,u,q,z,lambda. Each owner computes its point's
// incoming AND outgoing response, then only its own dF coefficient. No global
// chi reduction or floating-point atomics are required.
std::vector<double> gradient_host(const Boundary& b,const std::vector<double>& state,
                                 bool conductor,double f,std::size_t atoms,std::size_t moving) {
  const auto tile=b.distribution.tile();const auto& p=b.surface.points;
  const auto v=[&](std::size_t i,std::size_t c){return state[6*i+c];};
  std::vector<double> output(3*atoms),chi(tile.count);
  for(std::size_t l=0;l<tile.count;++l) {
    const std::size_t i=tile.begin+l,owner=p[i].atom_index;
    const double a=conductor?2.0*v(i,3):v(i,3)+(1.0-f)*v(i,5)-v(i,4);
    const double ell=conductor?0.0:f*v(i,5)/(2.0*pi),w=v(i,0)+v(i,1);
    double gx=0.0,gy=0.0,gz=0.0;
    const double self=p[i].gaussian_exponent*self_factor;
    chi[l]=conductor?-self*v(i,2)*v(i,2):v(i,0)*v(i,2)-ell*w*p[i].base_area*self/(2.0*p[i].radius);
    for(std::size_t j=0;j<p.size();++j) {
      if(i==j)continue;
      const double dx=p[i].position.x-p[j].position.x,dy=p[i].position.y-p[j].position.y,dz=p[i].position.z-p[j].position.z;
      const auto k=gaussian_coulomb_kernel(swig_combined_exponent(p[i].gaussian_exponent,p[j].gaussian_exponent),swig_distance(dx,dy,dz));
      const double ni=p[i].normal.x*dx+p[i].normal.y*dy+p[i].normal.z*dz;
      const double nj=p[j].normal.x*dx+p[j].normal.y*dy+p[j].normal.z*dz;
      const double ellj=conductor?0.0:f*v(j,5)/(2.0*pi);
      if(!conductor)chi[l]+=-v(i,2)*v(j,4)*k.potential-p[i].base_area*w*ellj*k.radial_coefficient*ni;
      if(owner==p[j].atom_index)continue;
      const double single=(v(i,4)*v(j,3)+v(j,4)*v(i,3))*k.radial_coefficient;
      gx+=single*dx;gy+=single*dy;gz+=single*dz;
      if(!conductor) {
        const double out=ell*(v(j,0)+v(j,1))*p[j].base_area*p[j].exposure;
        const double in=ellj*w*p[i].base_area*p[i].exposure;
        gx+=out*(k.radial_coefficient*p[j].normal.x+k.radial_derivative_over_distance*nj*dx)-
            in*(k.radial_coefficient*p[i].normal.x+k.radial_derivative_over_distance*ni*dx);
        gy+=out*(k.radial_coefficient*p[j].normal.y+k.radial_derivative_over_distance*nj*dy)-
            in*(k.radial_coefficient*p[i].normal.y+k.radial_derivative_over_distance*ni*dy);
        gz+=out*(k.radial_coefficient*p[j].normal.z+k.radial_derivative_over_distance*nj*dz)-
            in*(k.radial_coefficient*p[i].normal.z+k.radial_derivative_over_distance*ni*dz);
      }
    }
    for(std::size_t s=0;s<b.sources.size();++s) {
      if(s<moving && s==owner)continue;
      const auto& src=b.sources[s];
      const double dx=p[i].position.x-src.position.x,dy=p[i].position.y-src.position.y,dz=p[i].position.z-src.position.z;
      const double coefficient=-a*src.charge*gaussian_coulomb_kernel(p[i].gaussian_exponent,swig_distance(dx,dy,dz)).radial_coefficient;
      gx+=coefficient*dx;gy+=coefficient*dy;gz+=coefficient*dz;
      if(s<moving){output[3*s]-=coefficient*dx;output[3*s+1]-=coefficient*dy;output[3*s+2]-=coefficient*dz;}
    }
    output[3*owner]+=gx;output[3*owner+1]+=gy;output[3*owner+2]+=gz;
  }
  for(const auto& t:b.surface.exposure_derivatives) {
    if(t.point_index<tile.begin || t.point_index-tile.begin>=tile.count)
      throw std::invalid_argument("SWIG dF contraction crossed its point-owner partition");
    const double c=chi[t.point_index-tile.begin];const auto owner=p[t.point_index].atom_index;
    output[3*owner]+=c*t.derivative.x;output[3*owner+1]+=c*t.derivative.y;output[3*owner+2]+=c*t.derivative.z;
    output[3*t.other_atom]-=c*t.derivative.x;output[3*t.other_atom+1]-=c*t.derivative.y;output[3*t.other_atom+2]-=c*t.derivative.z;
  }
  for(double c:chi)if(!std::isfinite(c))throw std::overflow_error("SWIG exposure response overflow");
  return output;
}

#ifdef LIBSOLVENT_HAS_KOKKOS
std::vector<double> gradient_device(const Boundary& b,bool conductor,double f,
                                   std::size_t atoms,std::size_t moving) {
  const auto p=b.device->points;const auto s=b.device->state;const auto src=b.device->sources;
  const auto owners=b.device->owners;const auto pg=b.device->point_gradient;const auto chi=b.device->chi;
  const auto tile=b.distribution.tile();const std::size_t begin=tile.begin,n=b.surface.points.size();
  Kokkos::parallel_for("swig_owned_point_gradient",BoundaryDevicePolicy(0,tile.count),
    KOKKOS_LAMBDA(std::size_t l) {
      const std::size_t i=begin+l;
      const double a=conductor?2.0*s(i,3):s(i,3)+(1.0-f)*s(i,5)-s(i,4);
      const double ell=conductor?0.0:f*s(i,5)/(2.0*pi),w=s(i,0)+s(i,1),self=p(i,9)*self_factor;
      double cx=conductor?-self*s(i,2)*s(i,2):s(i,0)*s(i,2)-ell*w*p(i,7)*self/(2.0*p(i,6));
      double gx=0.0,gy=0.0,gz=0.0;
      for(std::size_t j=0;j<n;++j) {
        if(i==j)continue;
        const double dx=p(i,0)-p(j,0),dy=p(i,1)-p(j,1),dz=p(i,2)-p(j,2);
        const auto k=swig_gaussian_core(swig_combined_exponent(p(i,9),p(j,9)),swig_distance(dx,dy,dz));
        const double ni=p(i,3)*dx+p(i,4)*dy+p(i,5)*dz,nj=p(j,3)*dx+p(j,4)*dy+p(j,5)*dz;
        const double ellj=conductor?0.0:f*s(j,5)/(2.0*pi);
        if(!conductor)cx+=-s(i,2)*s(j,4)*k.potential-p(i,7)*w*ellj*k.radial_coefficient*ni;
        if(owners(i)==owners(j))continue;
        const double single=(s(i,4)*s(j,3)+s(j,4)*s(i,3))*k.radial_coefficient;
        gx+=single*dx;gy+=single*dy;gz+=single*dz;
        if(!conductor) {
          const double out=ell*(s(j,0)+s(j,1))*p(j,7)*p(j,8),in=ellj*w*p(i,7)*p(i,8);
          gx+=out*(k.radial_coefficient*p(j,3)+k.radial_derivative_over_distance*nj*dx)-in*(k.radial_coefficient*p(i,3)+k.radial_derivative_over_distance*ni*dx);
          gy+=out*(k.radial_coefficient*p(j,4)+k.radial_derivative_over_distance*nj*dy)-in*(k.radial_coefficient*p(i,4)+k.radial_derivative_over_distance*ni*dy);
          gz+=out*(k.radial_coefficient*p(j,5)+k.radial_derivative_over_distance*nj*dz)-in*(k.radial_coefficient*p(i,5)+k.radial_derivative_over_distance*ni*dz);
        }
      }
      for(std::size_t aidx=0;aidx<src.extent(0);++aidx) {
        if(aidx<moving && aidx==owners(i))continue;
        const double dx=p(i,0)-src(aidx,0),dy=p(i,1)-src(aidx,1),dz=p(i,2)-src(aidx,2);
        const double c=-a*src(aidx,3)*swig_gaussian_core(p(i,9),swig_distance(dx,dy,dz)).radial_coefficient;
        gx+=c*dx;gy+=c*dy;gz+=c*dz;
      }
      pg(l,0)=gx;pg(l,1)=gy;pg(l,2)=gz;chi(l)=cx;
    });
  Kokkos::View<double*[3],Kokkos::LayoutLeft> ag("swig_atom_gradient",atoms);
  int invalid_chi=0;
  Kokkos::parallel_reduce("swig_exposure_response_validity",BoundaryDevicePolicy(0,tile.count),
    KOKKOS_LAMBDA(std::size_t l,int& invalid){if(!swig_finite(chi(l)))++invalid;},invalid_chi);
  if(invalid_chi!=0)throw std::overflow_error("SWIG device exposure response overflow");
  const auto ap=b.device->atom_point_offsets,ai=b.device->atom_points;
  const auto dp=b.device->derivative_offsets,di=b.device->derivative_points;const auto dv=b.device->derivative_values;
  Kokkos::parallel_for("swig_atom_gradient_no_atomics",BoundaryDevicePolicy(0,atoms),
    KOKKOS_LAMBDA(std::size_t atom) {
      double gx=0.0,gy=0.0,gz=0.0;
      for(std::size_t t=ap(atom);t<ap(atom+1);++t){const auto l=ai(t);gx+=pg(l,0);gy+=pg(l,1);gz+=pg(l,2);}
      for(std::size_t t=dp(atom);t<dp(atom+1);++t){const double c=chi(di(t));gx+=c*dv(t,0);gy+=c*dv(t,1);gz+=c*dv(t,2);}
      if(atom<moving)for(std::size_t l=0;l<tile.count;++l) {
        const std::size_t i=begin+l;if(owners(i)==atom)continue;
        const double a=conductor?2.0*s(i,3):s(i,3)+(1.0-f)*s(i,5)-s(i,4);
        const double dx=p(i,0)-src(atom,0),dy=p(i,1)-src(atom,1),dz=p(i,2)-src(atom,2);
        const double c=a*src(atom,3)*swig_gaussian_core(p(i,9),swig_distance(dx,dy,dz)).radial_coefficient;
        gx+=c*dx;gy+=c*dy;gz+=c*dz;
      }
      ag(atom,0)=gx;ag(atom,1)=gy;ag(atom,2)=gz;
    });
  auto ha=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},ag);
  Kokkos::fence("swig analytic gradient complete");
  std::vector<double> flat(3*atoms);
  for(std::size_t a=0;a<atoms;++a)for(int c=0;c<3;++c)flat[3*a+c]=ha(a,c);
  return flat;
}
#endif
} // namespace

ContinuumCapacityCalibration calibrate_swig_boundary_capacity(
    const SolvationRequest& request,const ContinuumCalibrationOptions& options) {
  const bool distributed=boundary_distributed_request(request);
  const std::size_t atoms=request.molecule.atoms.size(),per_atom=request.swig.lebedev_points;
  int valid=per_atom!=0 && atoms<=std::numeric_limits<std::size_t>::max()/per_atom ? 1 : 0;
#ifdef LIBSOLVENT_HAS_MPI
  if(distributed && mpi_runtime_initialized())
    MPI_Allreduce(MPI_IN_PLACE,&valid,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
#endif
  if(!valid)throw std::length_error("SWIG calibration point count exceeds a rank's addressable range");
  BoundaryDistribution d(request,atoms*per_atom);
  auto surface=build_shared_swig_surface(d,request,false);
  const std::size_t rows=std::min(options.sample_rows,d.global_size());
  const RangeTile probe{(d.global_size()-rows)/2,rows};
  const bool conductor=request.model==ModelKind::COSMO;
  const double eps=std::max(request.solvent.dielectric,1.0),f=(1.0-1.0/eps)/(1.0+1.0/eps);
  std::unique_ptr<Boundary> storage;
  std::vector<double> input,output;
#ifdef LIBSOLVENT_HAS_KOKKOS
  BoundaryDeviceVector device_output;
#endif
  d.phase("SWIG capacity probe preparation failed on a rank",[&] {
    storage=std::make_unique<Boundary>(request,std::move(surface),d,false,f,true);
    if(!storage->device_enabled) {
      input.resize(d.global_size());output.resize(rows);
      for(std::size_t j=0;j<input.size();++j)input[j]=1.0+static_cast<double>(static_cast<int>(j%17)-8)/32.0;
    }
#ifdef LIBSOLVENT_HAS_KOKKOS
    else {
      device_output=BoundaryDeviceVector("swig_capacity_probe_output",rows);
      auto h=Kokkos::create_mirror_view(storage->device->global_input);
      for(std::size_t j=0;j<d.global_size();++j)h(j)=1.0+static_cast<double>(static_cast<int>(j%17)-8)/32.0;
      Kokkos::deep_copy(storage->device->global_input,h);Kokkos::fence("swig capacity probe ready");
    }
#endif
  });
  const auto& b=*storage;
  const std::array<Action,4> actions{Action::Single,Action::Single,Action::Dielectric,Action::Dielectric};
  const std::size_t count=conductor?1:4;
  const auto apply=[&](std::size_t which) {
    const bool transpose=which%2==1;
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(b.device_enabled) {b.apply_device_rows(b.device->global_input,device_output,probe,actions[which],transpose,f);return;}
#endif
    b.apply_host_rows(input,output,probe,actions[which],transpose,f);
    std::atomic_signal_fence(std::memory_order_seq_cst);
  };
  d.phase("SWIG capacity probe output is invalid on a rank",[&] {
    for(std::size_t which=0;which<count;++which) {
      apply(which);
#ifdef LIBSOLVENT_HAS_KOKKOS
      if(b.device_enabled) {
        auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},device_output);
        for(std::size_t l=0;l<rows;++l)if(!std::isfinite(h(l)))throw std::overflow_error("SWIG capacity operator overflow");
      } else
#endif
        for(double value:output)if(!std::isfinite(value))throw std::overflow_error("SWIG capacity operator overflow");
    }
  });
  return measure_boundary_capacity(d,options,probe,count,conductor?"S":"S+ST+M+MT",[&] {
    for(std::size_t which=0;which<count;++which)apply(which);
  });
}

SolvationResult solve_swig_matrix_free_electrostatics(const SolvationRequest& request,bool with_gradient,
    bool fuse_reciprocal_rhs,SwigReciprocalWork* reciprocal_work) {
  if(request.swig.reference_sphere && !request.swig.reciprocal_cg)
    throw std::invalid_argument("SWIG reference-sphere preconditioning requires reciprocal_cg");
  const bool distributed=boundary_distributed_request(request);
  const std::size_t atoms=request.molecule.atoms.size(), per_atom=request.swig.lebedev_points;
  int point_count_valid=per_atom!=0 && atoms<=std::numeric_limits<std::size_t>::max()/per_atom ? 1 : 0;
#ifdef LIBSOLVENT_HAS_MPI
  if(distributed && mpi_runtime_initialized())
    MPI_Allreduce(MPI_IN_PLACE,&point_count_valid,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
#endif
  if(!point_count_valid)throw std::length_error("SWIG point count exceeds a rank's addressable range");
  BoundaryDistribution d(request,atoms*per_atom);
  auto surface=build_shared_swig_surface(d,request,with_gradient);
  SolvationResult result;result.distributed=distributed;
  d.phase("SWIG result allocation failed",[&] {
    result.reaction_potential.resize(request.reaction_potential_points.size());
    if(with_gradient)result.gradient.resize(request.molecule.atoms.size());
  });
  const double eps=std::max(request.solvent.dielectric,1.0);
  if(eps==1.0){ result.continuum_timings = d.timings(); return result; }
  const bool conductor=request.model==ModelKind::COSMO;
  const double f=(1.0-1.0/eps)/(1.0+1.0/eps);
  const double scale=conductor?(1.0-1.0/eps)/(1.0+request.solvent.cosmo_dielectric_offset/eps):1.0;
  std::unique_ptr<Boundary> storage;
  d.phase("SWIG operator preparation failed",[&]{storage=std::make_unique<Boundary>(request,std::move(surface),d,with_gradient,f);});
  const auto& b=*storage;const auto tile=d.tile();
  auto run=[&](const LocalVector& rhs,Action action,bool transpose=false) {
    LocalVector output;std::size_t iterations=0;double residual=0.0;
    const auto& diagonal=action==Action::Single?b.single_diagonal:b.dielectric_diagonal;
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(b.device_enabled) {
      auto solved=device_boundary_gmres_view([&](BoundaryDeviceVector x,BoundaryDeviceVector y){b.apply_device(x,y,action,transpose,f);},
          rhs.device,diagonal.device,request.continuum_iteration,d);
      output.device=solved.solution;iterations=solved.iterations;residual=solved.relative_residual;
    } else
#endif
    {
      auto solved=matrix_free_gmres([&](const std::vector<double>& x){return b.apply_host(x,action,transpose,f);},
          rhs.host,diagonal.host,request.continuum_iteration,d);
      output.host=std::move(solved.solution);iterations=solved.iterations;residual=solved.relative_residual;
    }
    d.phase("SWIG iteration diagnostics overflow",[&] {
      if(iterations>std::numeric_limits<std::size_t>::max()-result.iterations)throw std::length_error("SWIG iteration count overflows");
      result.iterations+=iterations;result.residual=std::max(result.residual,residual);
    });
    return output;
  };
  LocalVector rhs;
  LocalVector bv;if(!conductor)bv=b.apply(b.potential,Action::Double,false,f);
  d.phase("SWIG right hand side preparation failed",[&] {
    rhs=b.allocate("swig_rhs");
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(b.device_enabled) {
      const auto v=b.potential.device,r=rhs.device,db=bv.device;
      Kokkos::parallel_for("swig_rhs",BoundaryDevicePolicy(0,tile.count),KOKKOS_LAMBDA(std::size_t l){r(l)=conductor?-v(l):-f*(v(l)-db(l)/(2.0*pi));});
      Kokkos::fence("swig rhs complete");
    } else
#endif
      for(std::size_t l=0;l<tile.count;++l)rhs.host[l]=conductor?-b.potential.host[l]:-f*(b.potential.host[l]-bv.host[l]/(2.0*pi));
  });
  LocalVector y;
  if(conductor)y=std::move(rhs);
  else y=run(rhs,Action::Dielectric);
  const bool new_cg=request.swig.reciprocal_cg;
  const bool need_dual=!conductor && (with_gradient || !request.reaction_potential_points.empty());
  LocalVector u,z;
  if(new_cg) {
    u=b.allocate("swig_primal_amplitude");
    if(need_dual) z=b.allocate("swig_adjoint_charge");
    auto data=[&](LocalVector& vector) {
#ifdef LIBSOLVENT_HAS_KOKKOS
      if(b.device_enabled)return vector.device.data();
#endif
      return vector.host.data();
    };
    const double* potential=b.potential.host.data();
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(b.device_enabled)potential=b.potential.device.data();
#endif
    SwigReciprocalWork work;
    const auto status=reciprocal::solve({b.device_enabled},b.surface,d,request.continuum_iteration,
        data(y),potential,data(u),need_dual?data(z):nullptr,fuse_reciprocal_rhs,request.swig.reference_sphere,work);
    result.iterations+=status.steps;result.residual=std::max(result.residual,status.residual);
    if(reciprocal_work)*reciprocal_work=work;
  } else u=run(y,Action::Single);
  LocalVector q;
  double local_energy=0.0;
  d.phase("SWIG physical charge and energy construction failed",[&] {
    q=b.allocate("swig_physical_charges");
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(b.device_enabled) {
      const auto p=b.device->points;const auto v=b.potential.device,amp=u.device,charge=q.device;const auto begin=tile.begin;
      Kokkos::parallel_for("swig_physical_charges",BoundaryDevicePolicy(0,tile.count),KOKKOS_LAMBDA(std::size_t l){charge(l)=p(begin+l,8)*amp(l);});
      Kokkos::parallel_reduce("swig_energy",BoundaryDevicePolicy(0,tile.count),KOKKOS_LAMBDA(std::size_t l,double& sum){sum+=v(l)*charge(l);},local_energy);
      Kokkos::fence("swig energy complete");
    } else
#endif
    {
      long double value=0.0L;
      for(std::size_t l=0;l<tile.count;++l){q.host[l]=b.surface.points[tile.begin+l].exposure*u.host[l];value+=static_cast<long double>(b.potential.host[l])*q.host[l];}
      local_energy=static_cast<double>(value);
    }
    if(!std::isfinite(local_energy))throw std::overflow_error("SWIG energy overflow");
  });
  result.energy=0.5*coulomb_prefactor*scale*d.sum(local_energy);
  d.phase("SWIG global energy overflow",[&]{if(!std::isfinite(result.energy))throw std::overflow_error("SWIG energy overflow");});
  if(!with_gradient && request.reaction_potential_points.empty()){ result.continuum_timings = d.timings(); return result; }
  LocalVector lambda,response,fv;
  d.phase("SWIG adjoint right hand side preparation failed",[&] {
    lambda=b.allocate("swig_lambda");
    if(conductor)z=b.allocate("swig_z");else if(!new_cg)fv=b.allocate("swig_adjoint_rhs");
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(b.device_enabled) {
      const auto p=b.device->points;const auto v=b.potential.device,charge=q.device,zz=z.device,ll=lambda.device,rr=fv.device;const auto begin=tile.begin;
      Kokkos::parallel_for("swig_adjoint_rhs",BoundaryDevicePolicy(0,tile.count),KOKKOS_LAMBDA(std::size_t l){ll(l)=0.0;if(conductor)zz(l)=-charge(l);else if(!new_cg)rr(l)=p(begin+l,8)*v(l);});
      Kokkos::fence("swig adjoint rhs complete");
    } else
#endif
      for(std::size_t l=0;l<tile.count;++l){lambda.host[l]=0.0;if(conductor)z.host[l]=-q.host[l];else if(!new_cg)fv.host[l]=b.surface.points[tile.begin+l].exposure*b.potential.host[l];}
  });
  if(!conductor){if(!new_cg)z=run(fv,Action::Single,true);lambda=run(z,Action::Dielectric,true);}
  d.phase("SWIG variational response preparation failed",[&] {
    response=b.allocate("swig_response");
#ifdef LIBSOLVENT_HAS_KOKKOS
    if(b.device_enabled) {
      const auto a=response.device,charge=q.device,zz=z.device,ll=lambda.device;
      Kokkos::parallel_for("swig_response",BoundaryDevicePolicy(0,tile.count),KOKKOS_LAMBDA(std::size_t l){a(l)=conductor?2.0*charge(l):charge(l)+(1.0-f)*ll(l)-zz(l);});
      Kokkos::fence("swig response complete");
    } else
#endif
      for(std::size_t l=0;l<tile.count;++l)response.host[l]=conductor?2.0*q.host[l]:q.host[l]+(1.0-f)*lambda.host[l]-z.host[l];
  });
  if(!request.reaction_potential_points.empty()) {
    d.phase("SWIG reaction potential contraction failed",[&] {
#ifdef LIBSOLVENT_HAS_KOKKOS
      if(b.device_enabled) {
        BoundaryDeviceVector phi("swig_phi",result.reaction_potential.size());
        const auto p=b.device->points;const auto queries=b.device->queries;const auto a=response.device;const auto begin=tile.begin,count=tile.count;
        Kokkos::parallel_for("swig_reaction_potential",BoundaryDevicePolicy(0,phi.extent(0)),KOKKOS_LAMBDA(std::size_t k) {
          double value=0.0;for(std::size_t l=0;l<count;++l){const auto i=begin+l;value+=a(l)*swig_gaussian_core(p(i,9),swig_distance(queries(k,0)-p(i,0),queries(k,1)-p(i,1),queries(k,2)-p(i,2))).potential;}phi(k)=value;
        });
        auto hp=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},phi);
        Kokkos::fence("swig phi complete");
        for(std::size_t k=0;k<result.reaction_potential.size();++k)result.reaction_potential[k]=hp(k);
      } else
#endif
        for(std::size_t k=0;k<result.reaction_potential.size();++k)for(std::size_t l=0;l<tile.count;++l) {
          const auto& p=b.surface.points[tile.begin+l];const auto& query=request.reaction_potential_points[k];
          result.reaction_potential[k]+=response.host[l]*gaussian_coulomb_kernel(p.gaussian_exponent,swig_distance(query.x-p.position.x,query.y-p.position.y,query.z-p.position.z)).potential;
        }
      for(double value:result.reaction_potential)if(!std::isfinite(value))throw std::overflow_error("SWIG local phi overflow");
    });
    d.sum(result.reaction_potential);
    d.phase("SWIG global reaction potential overflow",[&]{for(auto& value:result.reaction_potential){value*=0.5*coulomb_prefactor*scale;if(!std::isfinite(value))throw std::overflow_error("SWIG phi overflow");}});
  }
  if(with_gradient) {
    std::vector<double> state;
    const std::array<const LocalVector*,6> fields{&b.potential,&y,&u,&q,&z,&lambda};
    d.phase("SWIG final state packing preparation failed",[&] {
#ifdef LIBSOLVENT_HAS_KOKKOS
      if(!b.device_enabled)
#endif
      {
        if(b.surface.points.size()>state.max_size()/6)throw std::length_error("SWIG global state overflows");
        state.resize(6*b.surface.points.size());
      }
    });
    // Gather each completed state once, after all solves. Device gathers use
    // the selected MPI staging policy; a serial device solve stays resident.
    // CPU and device branches have identical gather/column-pack phases.
    for(std::size_t c=0;c<6;++c) {
#ifdef LIBSOLVENT_HAS_KOKKOS
      if(b.device_enabled) {
        const auto full=d.gather_device(fields[c]->device,b.device->global_input,
          b.device->host_local,b.device->host_global,b.direct);
        d.phase("SWIG final state gather storage failed",[&] {
          const auto packed=b.device->state;const auto n=b.surface.points.size();
          Kokkos::parallel_for("swig_final_state_column",BoundaryDevicePolicy(0,n),
            KOKKOS_LAMBDA(std::size_t i){packed(i,c)=full(i);});
          Kokkos::fence("swig final state column complete");
        });
      } else
#endif
      {
        const auto& full=d.gather(fields[c]->host);
        d.phase("SWIG final state gather storage failed",[&]{for(std::size_t i=0;i<full.size();++i)state[6*i+c]=full[i];});
      }
    }
    std::vector<double> flat;
    d.phase("SWIG analytic geometry contraction failed",[&] {
      const auto atoms=request.molecule.atoms.size();
      if(atoms>flat.max_size()/3)throw std::length_error("SWIG atom gradient overflows");
      const auto moving=request.electrostatic_sources.empty()?atoms:0;
#ifdef LIBSOLVENT_HAS_KOKKOS
      if(b.device_enabled)flat=gradient_device(b,conductor,f,atoms,moving);
      else
#endif
        flat=gradient_host(b,state,conductor,f,atoms,moving);
      for(double value:flat)if(!std::isfinite(value))throw std::overflow_error("SWIG local gradient overflow");
    });
    d.sum(flat);
    d.phase("SWIG global gradient export failed",[&] {
      const double energy_scale=0.5*coulomb_prefactor*scale;
      for(std::size_t a=0;a<result.gradient.size();++a) {
        result.gradient[a]={flat[3*a]*energy_scale,flat[3*a+1]*energy_scale,flat[3*a+2]*energy_scale};
        if(!std::isfinite(result.gradient[a].x)||!std::isfinite(result.gradient[a].y)||!std::isfinite(result.gradient[a].z))throw std::overflow_error("SWIG gradient overflow");
      }
    });
  }
  { result.continuum_timings = d.timings(); return result; }
}
} // namespace libsolvent::detail
