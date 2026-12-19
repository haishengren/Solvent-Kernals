#pragma once
#include <libsolvent/types.hpp>
#include <vector>

namespace libsolvent {
// Energy-only estimate on (2*grid_points)^3 cells, in the same physical box.
// fine_residual is the unmixed KH defect, NOT a convergence guarantee.
struct OzTwoGridEstimate {
  double energy;        // eV, stationary KH functional
  double direct_moment; // dimensionless integral of sum_s rho_s c_s
  double fine_residual;
  double coarse_residual;
  std::size_t coarse_iterations;
  std::size_t correction_iterations;
  double cubic_volume; // signed integral of cubed site-averaged deficit, angstrom^3
};

// correction_steps bounds coarse updates between the two fine smoothing
// steps. Zero is a matched no-correction control. Always uses stationary KH.
OzTwoGridEstimate oz_two_grid_energy(const SolvationRequest &coarse,
                                     std::size_t correction_steps);

// Use periodic, zero-mean Coulomb electrostatics on the KH grid. Neutral
// solute and solvent only. LJ, closure and bulk susceptibility are unchanged.
// Optional zero-based wca_sites retain only WCA repulsion for the specified
// solvent sites in solute-solvent LJ pairs, not in the bulk susceptibility.
// Pass the same indices to the LJ tail. The default retains the full LJ model.
// oz_periodic_kh converges the requested mesh and returns its correlations.
SolvationResult oz_periodic_kh(const SolvationRequest &request,
                                const std::vector<std::size_t> &wca_sites = {});
// Same input contract as oz_periodic_kh. The direct solve replaces the
// enhanced KH branch by PSE-2, keeping the supplied bulk XVV unchanged.
// Optionally seed with a site-major direct correlation on this mesh.
SolvationResult oz_periodic_pse2(const SolvationRequest &request,
                                  const std::vector<std::size_t> &wca_sites = {},
                                  const std::vector<double> &seed = {});
OzTwoGridEstimate oz_periodic_two_grid_energy(
    const SolvationRequest &coarse, std::size_t correction_steps,
    const std::vector<std::size_t> &wca_sites = {});

// Complete external potential in eV/e at each resolution, including the
// 18*n*n ghost samples of oz_kh_field(periodic=true) on each mesh.
// Replaces atom charges. Neutral external molecule, fixed LJ contacts.
OzTwoGridEstimate oz_field_two_grid_energy(
    const SolvationRequest &coarse, const std::vector<double> &coarse_potential,
    const std::vector<double> &fine_potential, std::size_t correction_steps,
    const std::vector<std::size_t> &wca_sites = {});

// First-order uniform-solvent integral over the exterior of the cubic box.
// Add once to the energy (eV) and dimensionless moment before pressure
// correction.
struct OzTailCorrection {
  double energy;
  double direct_moment;
};
OzTailCorrection oz_lj_tail(const SolvationRequest &request,
                            const std::vector<std::size_t> &wca_sites = {});
} // namespace libsolvent

namespace SolventKernals {
using libsolvent::oz_lj_tail;
using libsolvent::oz_periodic_kh;
using libsolvent::oz_periodic_pse2;
using libsolvent::oz_periodic_two_grid_energy;
using libsolvent::oz_two_grid_energy;
using libsolvent::oz_field_two_grid_energy;
using libsolvent::OzTailCorrection;
using libsolvent::OzTwoGridEstimate;
} // namespace SolventKernals
