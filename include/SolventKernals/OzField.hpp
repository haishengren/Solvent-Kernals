#pragma once
#include <libsolvent/types.hpp>
#include <vector>

namespace libsolvent {
// Host-owned result. A previous result supplies an optional initial guess,
// never a substitute for checking the new unmixed closure defect.
struct OzFieldResult {
  double energy;                     // Raw closure energy, eV
  double direct_moment;             // dimensionless integral of sum rho_s c_s
  double residual;
  std::size_t iterations;
  std::vector<double> charge;         // dE/dphi in e, same layout as input
  std::vector<double> direct;         // site-major direct correlations
  double cubic_volume; // signed integral of cubed site-averaged deficit, angstrom^3
  // Optional derivative of direct_moment with respect to phi (e/eV).
  std::vector<double> moment_gradient{};
  std::size_t adjoint_iterations{};
  double adjoint_residual{};
  std::vector<double> adjoint_seed{}; // site-major; only a warm start
};

// Uncharged Weeks-Chandler-Andersen repulsive reference. Uses mixed LJ
// parameters and the request's distance floor, ignores atomic charges.
// Returns raw KH energy and correlations, not a pressure-corrected energy.
SolvationResult oz_wca_cavity(const SolvationRequest &request);

// The complete electrostatic potential (eV per e) replaces atom charges.
// Atom positions and LJ interactions are retained (WCA for selected site indices). Unsplit radial KH only.
// For a neutral external molecule, periodic=true additionally takes 18 n^2
// samples: x,y,z faces, negative then positive, 3 layers nearest first.
// Each plane has the two remaining axes in ascending order, first fastest.
// Neutrality of the input field is the caller's responsibility.
// differentiate_moment requests a separate linear solve at the same tolerance.
// charge always differentiates raw KH; moment_gradient uses the same layout.
OzFieldResult oz_kh_field(const SolvationRequest &request,
                          const std::vector<double> &potential,
                          const OzFieldResult *previous = nullptr,
                          bool periodic = false,
                          const std::vector<std::size_t> &wca_sites = {},
                          bool differentiate_moment = false);

// Same layout and KH input request as oz_kh_field; use PSE-2 for
// the solute closure and its derivatives. The bulk is not recomputed.
OzFieldResult oz_pse2_field(const SolvationRequest &request,
                            const std::vector<double> &potential,
                            const OzFieldResult *previous = nullptr,
                            bool periodic = false,
                            const std::vector<std::size_t> &wca_sites = {},
                            bool differentiate_moment = false);
} // namespace libsolvent

namespace SolventKernals {
using libsolvent::OzFieldResult;
using libsolvent::oz_kh_field;
using libsolvent::oz_pse2_field;
using libsolvent::oz_wca_cavity;
} // namespace SolventKernals
