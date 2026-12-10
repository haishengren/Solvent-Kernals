#pragma once

#include "libsolvent/sasa.hpp"

#include <memory>

namespace libsolvent::detail {

// Immutable SAS geometry and fixed area weights. Copies share the prepared
// snapshot; concurrent evaluations retain independent integration scratch.
class PreparedSasa {
public:
  PreparedSasa(const Molecule& molecule, const std::vector<double>& atomic_radii,
               double probe_radius, const std::vector<double>& coefficients);

  // Areas outside [atom_begin, atom_end) are zero. Gradient entries cover
  // every atom affected by the owned areas, matching weighted_sasa(). With
  // with_gradient=false, gradient is empty and derivative work is skipped.
  SphereUnionAreas evaluate(std::size_t atom_begin, std::size_t atom_end,
                           bool with_gradient = true) const;

  // Positive scheduling proxies for the clamped ownership range:
  // (1 + total atoms) + (non-self candidates in the conservative x window)^2.
  // These count candidate work, not actual caps or measured capacity.
  std::vector<double> owner_work_estimates(std::size_t atom_begin,
                                         std::size_t atom_end) const;

private:
  struct Data;
  std::shared_ptr<const Data> data_;
};

} // namespace libsolvent::detail
