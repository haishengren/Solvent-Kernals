#pragma once
#include "libsolvent/types.hpp"
#include <stdexcept>

namespace libsolvent::examples {
inline Molecule water_cluster(std::size_t copies) {
  Molecule molecule;
  if (copies == 0 || copies > molecule.atoms.max_size()/3)
    throw std::invalid_argument("--molecules must be positive and fit the atom vector");
  molecule.atoms.reserve(3*copies);
  for (std::size_t index=0; index<copies; ++index) {
    const double x=8.0*static_cast<double>(index);
    molecule.atoms.push_back({8,-.834,1.52,{x,0,0}});
    molecule.atoms.push_back({1,.417,1.20,{x+.7572,.5860,0}});
    molecule.atoms.push_back({1,.417,1.20,{x-.7572,.5860,0}});
  }
  return molecule;
}
} // namespace libsolvent::examples
