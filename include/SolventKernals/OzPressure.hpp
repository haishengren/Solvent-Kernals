#pragma once
#include <libsolvent/rism_io.hpp>
#include <SolventKernals/OzField.hpp>

namespace libsolvent {
// Scalar postprocessing, not a contribution to the field or its derivatives.
struct OzPressureResult {
  double excess_pressure; // eV/angstrom^3, compressibility route minus ideal
  double partial_volume;  // angstrom^3, includes the translation term
  double excess_volume;   // angstrom^3, relative to the decoupled solute
  double pcplus;          // eV, conventional partial-volume PC+
  double insertion_pcplus; // eV, PC+ difference from zero coupling
};

// Pure neutral molecular XVV. Supply the uncorrected energy in eV and
// dimensionless sum_s rho_s integral c_s dr, including any tail in BOTH.
OzPressureResult oz_pressure(const AmberXvvData &bulk, double energy,
                             double direct_moment);

// Signed cube of the density-weighted site deficit, integrated in angstrom^3.
// For a converged direct KH result with all site fields; no exterior term.
double oz_cubic_volume(const AmberXvvData &bulk, const SolvationResult &result,
                       double grid_spacing);

// Optional split pressure correction for ONE compact neutral guest, in eV.
// Include the LJ tail once in both energy and moment. Nonadditive across
// disconnected guests; compute independent insertions separately. Energy only.
double oz_collective_insertion(const AmberXvvData &bulk, double energy,
                               double direct_moment, double cubic_volume);

// Split pressure only on uncharged insertion, keeping PC+ for charging.
// One compact neutral guest and one pure neutral solvent. Rebuild if the
// geometry, contact potential, solvent or mesh changes. Use matched LJ
// tails in both moments and the final raw KH energy. For an external field
// add moment_slope() * moment_gradient to the raw KH charge.
class OzInsertionReference {
public:
  OzInsertionReference(const AmberXvvData &bulk, double uncharged_moment,
                       double uncharged_cubic_volume);
  // Normalize only site displacement beyond the uncharged solvent-sized
  // cavity. Use two independent tagged solvent solves in the same liquid:
  // full LJ with native charges (tail included in the direct moment), then
  // zero charges with the guest protocol's LJ/WCA selection (volume in A^3).
  static OzInsertionReference tagged(const AmberXvvData &bulk,
                                      double uncharged_moment,
                                      double uncharged_cubic_volume,
                                      double tagged_moment,
                                      double tagged_uncharged_cubic_volume);
  // Raw charged energy in eV, dimensionless charged direct moment.
  double evaluate(double energy, double direct_moment) const;
  // dE/dM at fixed uncharged reference, in eV.
  double moment_slope() const noexcept { return pressure_k_; }
  // Signed contributions subtracted from the uncharged energy, in eV.
  double molecular_work() const noexcept { return molecular_; }
  double site_work() const noexcept { return site_; }

private:
  friend struct OzPackingCycle;
  double moment_, pressure_k_, molecular_, site_;
  double packing_shift_ = 0.; // raw PSE-2 minus KH at zero charge
};

// Compact results for a converged neutral periodic solve. Energy (eV)
// and direct moment INCLUDE the exterior LJ tail. Volumes in angstrom^3.
struct OzPeriodicWork {
  double energy, direct_moment, cubic_volume, entropy_volume;
  std::size_t iterations;
  double residual;
};

// fp32_history stores normalized DIIS defects and field differences in
// float; all absolute fields, sums and the convergence check stay in double.
// shift=0: direct iteration. A numerical shift in (0,1] iterates h+shift*c
// instead. Both paths check the unmodified equation before returning.
OzPeriodicWork oz_periodic_work(const SolvationRequest &request,
                                const std::vector<std::size_t> &wca_sites = {},
                                double shift = .25, bool fp32_history = true);

// PSE-2 packing, KH charging. In a charge-free liquid, or with zero
// atomic charges, charged is the same solved state as uncharged.
struct OzPackingCycle {
  OzPeriodicWork uncharged, packing, charged;
  OzInsertionReference reference(const AmberXvvData &bulk, double tagged_moment,
                                  double tagged_entropy_volume) const;
  double evaluate(const AmberXvvData &bulk, double tagged_moment,
                  double tagged_entropy_volume) const;
};

// Same numerical shift for all three states.
// Atomic sources only. For QM response set the atomic charges to zero and
// reuse reference() for all KH fields with the same LJ contacts and mesh.
OzPackingCycle oz_packing_cycle(const SolvationRequest &request,
                                 const std::vector<std::size_t> &wca_sites = {},
                                double shift = .25, bool fp32_history = true);

// Single neutral guest in a pure neutral liquid. Solver preset for the
// shifted packing cycle; keep the caller's mesh, tolerance and iteration cap.
// Supply the full KH tag moment and uncharged KH tag entropy volume (A^3).
inline double oz_solvation_energy(SolvationRequest request, const AmberXvvData &bulk,
                                  double tagged_moment, double tagged_entropy_volume,
                                  const std::vector<std::size_t> &wca_sites = {}) {
  request.rism_iteration.acceleration = RismAcceleration::DIIS;
  request.rism_iteration.coefficient_limit = 256.;
  request.rism_iteration.stationary_energy = true;
  request.rism_mixing = 1.;
  return oz_packing_cycle(request, wca_sites)
      .evaluate(bulk, tagged_moment, tagged_entropy_volume);
}

// Fixed neutral molecular fragments, labelled 0..F-1 in atom order. All
// energies include the exterior LJ tail ONCE. Use the same WCA indices and
// request as for the converged periodic KH solve. Energy only, no derivatives.
struct OzFragmentResult {
  double energy;         // fragment split, eV
  double global_energy;  // single-count control, eV
  double raw_energy;     // KH before pressure correction, eV
  double cubic_volume;   // joint signed site depletion, angstrom^3
  std::vector<double> moments; // dimensionless, including each fragment's tail
};
OzFragmentResult oz_fragment_insertion(
    const AmberXvvData &bulk, const SolvationRequest &q,
    const SolvationResult &result, const std::vector<std::size_t> &fragments,
    const std::vector<std::size_t> &wca_sites = {});
// For an external potential the caller ensures neutral fragment asymptotes.
OzFragmentResult oz_field_fragment_insertion(
    const AmberXvvData &bulk, const SolvationRequest &q,
    const OzFieldResult &result, const std::vector<std::size_t> &fragments,
    const std::vector<std::size_t> &wca_sites = {});
} // namespace libsolvent

namespace SolventKernals {
using libsolvent::OzPressureResult;
using libsolvent::OzInsertionReference;
using libsolvent::OzFragmentResult;
using libsolvent::oz_fragment_insertion;
using libsolvent::oz_field_fragment_insertion;
using libsolvent::OzPeriodicWork;
using libsolvent::OzPackingCycle;
using libsolvent::oz_periodic_work;
using libsolvent::oz_packing_cycle;
using libsolvent::oz_solvation_energy;
using libsolvent::oz_pressure;
using libsolvent::oz_cubic_volume;
using libsolvent::oz_collective_insertion;
} // namespace SolventKernals
