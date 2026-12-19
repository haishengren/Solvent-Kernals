#pragma once
#include <libsolvent/rism_io.hpp>

namespace libsolvent {
// Periodic KH monomer fields for an external neutral potential (eV/e).
// Same grid and ghost planes as oz_kh_field(periodic=true). No AO adjoint.
SolvationResult oz_pair_fields(const SolvationRequest &request,
                               const std::vector<double> &potential,
                               const std::vector<std::size_t> &wca_sites = {});

// Infinite-dilution pair indirect correlation gamma, dimensionless. Inputs
// must be full periodic monomer solutions for the same XVV and spacing.
// [z][y][x], x fastest: shift B by +index*spacing relative to A after
// aligning grid centers. All translations are circular. No bare interaction.
std::vector<double> oz_pair_indirect(const AmberXvvData &bulk,
                                     const SolvationResult &a,
                                     const SolvationResult &b,
                                     double grid_spacing);

// Solvent-mediated energy (eV) from gamma at one translation. The same KH
// closure is applied to the solvated and vacuum pair. Supply the host's
// bare interaction energy in eV, not the total energy of the complex.
double oz_pair_kh(double temperature, double gamma, double bare_energy);
} // namespace libsolvent

namespace SolventKernals {
using libsolvent::oz_pair_fields;
using libsolvent::oz_pair_indirect;
using libsolvent::oz_pair_kh;
} // namespace SolventKernals
