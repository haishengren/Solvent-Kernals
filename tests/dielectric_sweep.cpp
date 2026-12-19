#include <SolventKernals/DielectricSweep.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
using namespace SolventKernals::research;
void near(double a,double b){if(!(std::abs(a-b)<1e-9))throw std::runtime_error("Incorrect dielectric sweep");}
int main(){
  using V=DielectricSweep::Vector;
  // Two independent geometrical modes. q sums to zero; exact shifted responses differ.
  V p{2.,-1.},q{-1.,1.};
  auto M=[](const V& v){return V{-.3*v[0],.2*v[1]};};
  auto s=DielectricSweep::prepare(p,q,M);
  if(s.order()!=2)return 1;
  for(double e:V{1,1.88,4.7,78.4,1e6}){
    double f=(e-1)/(e+1);
    near(s.evaluate(e).kcal_mol,.5*f*(-2.6/(1+.3*f)-.8/(1-.2*f)));
  }
  near(s.evaluate(std::numeric_limits<double>::infinity()).kcal_mol,-1.5);
  try{s.evaluate(.8);return 1;}catch(const std::invalid_argument&){}
  try{DielectricSweep::prepare(p,V{0,1},M);return 1;}catch(const std::invalid_argument&){}
  try{DielectricSweep bad({0},{1},0.,2.);return 1;}catch(const std::invalid_argument&){}
  near(DielectricSweep::prepare({0.,0.},{0.,0.},M).evaluate(80.).kcal_mol,0.);
}
