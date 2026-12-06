#pragma once
#include "types.hpp"
#include <cstddef>
#include <limits>
#include <vector>

namespace libsolvent {

// Exact exposed areas of the union of probe-expanded atomic balls. Areas are
// in A^2; gradient is the Cartesian derivative of sum_i coefficient_i*area_i,
// with the supplied radii, probe and coefficients held fixed. Its units are
// coefficient*A. No surface-point sampling or smoothing is used.
struct SphereUnionAreas {
  std::vector<double> areas;
  std::vector<Vec3> gradient;
  double weighted_area{0.0};
  // Hard-sphere SAS has no unique derivative at coincident ball boundaries
  // and some tangencies (including machine-unresolved ones). Areas remain
  // usable there, but callers must
  // not interpret gradient as a classical derivative when this is false.
  bool differentiable{true};
};

// atomic_radii and nonempty coefficients must contain one entry per atom.
// Empty coefficients mean one for every atom. All atomic radii must be
// positive and finite, and probe_radius must be nonnegative and finite.
// Coincident equal balls assign their area to the lowest atom index and mark
// differentiable=false, avoiding double counting of the union boundary.
// Optional [atom_begin,atom_end) partitions ownership of area contributions:
// areas outside the range are zero, while gradient still has entries for all
// atoms affected by owners in the range. Disjoint ranges can be reduced to
// obtain the complete result; this supports MPI atom ownership without
// replicating the expensive arc construction on every rank.
SphereUnionAreas weighted_sasa(
    const Molecule& molecule, const std::vector<double>& atomic_radii,
    double probe_radius, const std::vector<double>& coefficients = {},
    std::size_t atom_begin = 0,
    std::size_t atom_end = std::numeric_limits<std::size_t>::max());

} // namespace libsolvent
