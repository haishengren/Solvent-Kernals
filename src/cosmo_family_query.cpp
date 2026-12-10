#include "SolventKernals/CosmoResponseFamily.hpp"
#include <cmath>
#include <stdexcept>

namespace SolventKernals::research {
CosmoFamilyEstimate CosmoResponseFamily::evaluate(const std::vector<double>& q) const {
  if(status==CosmoFamilyStatus::NoPositiveMinorant)throw std::logic_error("there is no usable COSMO family energy window");
  if(q.size()!=source_count)throw std::invalid_argument("source charge count does not match the prepared COSMO family");
  for(auto x:q)if(!std::isfinite(x))throw std::invalid_argument("nonfinite source charge");
  CosmoFamilyEstimate e;e.potential_eV_per_e.resize(q.size());e.potential_error_bound_eV_per_e.resize(q.size());
  long double upper=0.,width=0.;
  for(std::size_t i=0;i<q.size();++i){
    long double potential=0.,r=0.;
    for(std::size_t j=0;j<q.size();++j){
      potential+=static_cast<long double>(upper_matrix_eV[i*q.size()+j])*q[j];
      r+=static_cast<long double>(width_root_[i*q.size()+j])*q[j];
    }
    upper+=q[i]*potential;width+=r*r;e.potential_eV_per_e[i]=static_cast<double>(2*potential);
  }
  e.upper_eV=static_cast<double>(upper); e.width_eV=static_cast<double>(width);
  e.lower_eV=static_cast<double>(upper-width);
  for(std::size_t i=0;i<q.size();++i)
    e.potential_error_bound_eV_per_e[i]=2.*std::sqrt(width_matrix_eV[i*q.size()+i])*std::sqrt(e.width_eV);
  if(!std::isfinite(e.upper_eV)||!std::isfinite(e.lower_eV)||!std::isfinite(e.width_eV))
    throw std::overflow_error("COSMO family energy is not representable");
  return e;
}
} // namespace SolventKernals::research
