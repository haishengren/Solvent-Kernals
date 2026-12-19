#pragma once

#include "types.hpp"

namespace libsolvent {

// Contributions to the existing SMD CDS expression in eV. The descriptor
// terms are algebraic components, not separate thermodynamic observables.
// Water uses the aqueous coefficients instead of the six organic terms.
struct SmdCdsTerms {
  double aqueous{}, refractive{}, acidity{}, basicity{};
  double surface_tension{}, aromaticity{}, halogenicity{};

  double energy() const noexcept {
    return aqueous + refractive + acidity + basicity +
           surface_tension + aromaticity + halogenicity;
  }
};

// Fixed geometry and bond graph; intrinsic CDS radii and probe in Angstrom.
// All geometry work is finished at construction. Evaluation requires only
// parameterized solvent descriptors. No partial charges or runtime needed.
class SmdCdsPlan {
public:
  explicit SmdCdsPlan(const Molecule& molecule, double probe_radius = 0.4);
  SmdCdsTerms evaluate(const SolventParameters& solvent) const;
  // Intrinsic CDS exposed patches in input atom order (Angstrom^2).
  const std::vector<double>& atom_areas() const noexcept { return atom_areas_; }
  double area() const noexcept { return area_; } // Angstrom^2
  // Exposed patches projected radially onto the intrinsic atomic spheres.
  // No reentrant surface; the standard CDS energy still uses area().
  double contact_area() const noexcept { return contact_; } // Angstrom^2

private:
  std::vector<double> atom_areas_;
  double probe_, area_{}, contact_{};
  double water_, n_, alpha_, beta_;
};

} // namespace libsolvent
