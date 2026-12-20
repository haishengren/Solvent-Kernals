#include <SolventKernals/SurfaceCpcm.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using V=std::vector<double>;
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
double dot(const V& a,const V& b) {
  double v=0; for(std::size_t i=0;i<a.size();++i)v+=a[i]*b[i]; return v;
}
}
int main(){
  using SolventKernals::SurfaceCpcmPlan;
  constexpr double ke=14.3996454784255,eps=78.3553;
  const std::vector<libsolvent::Vec3> xyz={{0,0,0},{.37,.1,.6},{1.2,.3,-.2},{3,0,0}};
  const V z={1.9,1.6,2.1,3.2}, f={1.,.8,.5,0.}, a={.3,-1.,.2,7.}, b={-.8,.1,.5,-1.};
  SurfaceCpcmPlan plan(xyz,z,f,eps);
  const auto qa=plan.apply(a),qb=plan.apply(b);
  check(std::abs(dot(qa.charges_e,b)-dot(qb.charges_e,a))<1e-12,"reciprocity");
  check(qa.charges_e[3]==0. && qb.charges_e[3]==0.,"inactive surface charge");
  for(std::size_t i=0;i<3;++i){
    double sq=0;
    for(std::size_t j=0;j<3;++j){
      double g=std::sqrt(2/std::acos(-1.))*z[i]/f[i];
      if(i!=j){
        const auto d=std::hypot(xyz[i].x-xyz[j].x,xyz[i].y-xyz[j].y,xyz[i].z-xyz[j].z);
        g=std::erf(z[i]*z[j]/std::hypot(z[i],z[j])*d)/d;
      }
      sq+=g*qa.charges_e[j];
    }
    check(std::abs(ke*sq+(1.-1./eps)*a[i])<2e-11,"independent physical S q = -f V");
  }
  V u=a,v=a;
  for(std::size_t j=0;j<a.size();++j){u[j]+=.0001*b[j];v[j]-=.0001*b[j];}
  const auto plus=plan.apply(u),minus=plan.apply(v);
  check(std::abs((plus.polarization_eV-minus.polarization_eV)/.0002-dot(qa.charges_e,b))<5e-10,
        "charges are the derivative of the reported polarization energy");
  const auto repeat=plan.apply(a);
  check(repeat.iterations==0 && repeat.relative_residual<=1e-11,"history fails to reproduce spanned field");
  // A valid-looking but wrong factor must not bypass the true residual.
  const V identity={1,0,0,0,1,0,0,0,1};
  const auto corrected=plan.apply_factored(a,1.e-11,identity);
  check(corrected.iterations>0 && corrected.relative_residual<=1.e-11,
        "uncorrected host factor");
  check(std::abs(corrected.polarization_eV-qa.polarization_eV)<1.e-12,
        "host factor changed C-PCM energy");
  check(plan.active_size()==3 && plan.scaled_matrix().size()==9,"inactive rows in factor");
  for(const auto& bad: {V{1},V{1,0,0,0,0,0,0,0,1}}) {
    bool rejected=false;
    try {plan.apply_factored(a,1.e-11,bad);} catch(const std::invalid_argument&){rejected=true;}
    check(rejected,"invalid C-PCM factor");
  }
  V delta=b; for(std::size_t j=0;j<b.size();++j)delta[j]-=a[j];
  const double fwd=qa.polarization_eV+dot(qa.charges_e,delta)-qb.polarization_eV;
  const double rev=qb.polarization_eV-dot(qb.charges_e,delta)-qa.polarization_eV;
  check(fwd>0 && std::abs(fwd-rev)<1e-12,"directional frozen relaxation");
  SurfaceCpcmPlan vac(xyz,z,f,1);
  check(vac.apply(a).polarization_eV==0.,"dielectric-one limit");
  SurfaceCpcmPlan perfect(xyz,z,f,std::numeric_limits<double>::infinity());
  check(std::abs(perfect.apply(a).polarization_eV*(1.-1./eps)-qa.polarization_eV)<1e-12,
        "perfect-conductor limit");
  bool threw=false; try {plan.apply({0});} catch(const std::invalid_argument&){threw=true;}
  check(threw,"input length must be checked");
}
