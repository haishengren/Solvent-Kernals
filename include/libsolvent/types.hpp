#pragma once
#include <cstddef>
#include <limits>
#include <string>
#include <vector>
#include "parallel.hpp"

namespace libsolvent {

struct Vec3 {
  double x{0.0}, y{0.0}, z{0.0};
  Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
  Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
};
Vec3 operator+(Vec3 a, const Vec3& b);
Vec3 operator-(Vec3 a, const Vec3& b);
Vec3 operator*(Vec3 a, double s);
double dot(const Vec3& a, const Vec3& b);
double norm(const Vec3& a);

struct Atom {
  int atomic_number{0};
  double charge{0.0};
  // Supplied continuum radius in A. Parameterized SMD in Intrinsic mode uses
  // its separate Coulomb/CDS tables; AtomProvided SMD uses this value.
  double radius{1.5};
  Vec3 position{};
  // Optional 3D-RISM solute Lennard-Jones parameters: sigma in A, epsilon
  // in eV. Zero epsilon disables this atom's LJ interaction.
  double rism_lj_sigma{0.0};
  double rism_lj_epsilon{0.0};
};

// Optional molecular connectivity supplied by a quantum-chemistry driver.
// SMD can use this graph to avoid treating close non-bonded contacts as COT
// neighbours; an empty graph preserves distance-based inference.
struct Bond {
  std::size_t first{0};
  std::size_t second{0};
  unsigned order{1};
};

struct Molecule {
  std::vector<Atom> atoms;
  std::vector<Bond> bonds;
  double total_charge() const;
};

// A charge source is an electronic-density/ESP adapter boundary.  Quantum
// chemistry drivers can populate this list with fitted or quadrature charges;
// an empty list keeps the historical atom-charge fallback.
struct ChargeSource {
  Vec3 position{};
  double charge{0.0};
};

// A quadrature point for an all-electron density supplied by a quantum
// chemistry driver. `density` is positive electron number per A^3 and
// `weight` is the quadrature volume in A^3; the resulting electrostatic source
// is therefore -density*weight in electron-charge units. Nuclear sources are
// generated from Atom::atomic_number when this list is non-empty.
struct ElectronDensityPoint {
  Vec3 position{};
  double density{0.0};
  double weight{1.0};
};

// Per-site parameters for reference channels and the bulk-response OZ equation.
// correlation_length belongs to the reference functional; charge/density/LJ
// parameters also define the OZ solvent-site interactions.
struct RismSite {
  std::string name;
  double charge{0.0}; // elementary-charge units
  double bulk_density{1.0}; // site number density in A^-3
  double correlation_length{1.5}; // Angstrom
  double lj_sigma{0.0}; // Angstrom; Lorentz mixing with solute sigma
  double lj_epsilon{0.0}; // eV; Berthelot mixing with solute epsilon
};

// Isotropic Fourier-space OZ response. Samples include k=0, at
// k=j*wave_number_spacing (A^-1). Dimensionless values map c_hat to h_hat;
// no cell-volume factor is applied. Layout: [target][source][sample].
struct RismRadialSusceptibility {
  double wave_number_spacing{0.0};
  std::size_t sample_count{0};
  std::vector<double> values;
};

struct SolventParameters {
  std::string name{"water"};
  double dielectric{78.3553};
  // Supplied continuum probe in Angstrom. Intrinsic parameterized SMD adds
  // no probe to its Coulomb radii; its CDS expansion is set separately below.
  double probe_radius{1.4};
  // Minnesota/NWChem CDS uses the Bondi/Mantina VDW table + 0.4 Angstrom.
  double smd_probe_radius{0.4};
  double ionic_strength{0.0};
  double temperature{298.15};
  double surface_tension{0.005};
  // Legacy optional SMD non-electrostatic surface coefficients. They are used
  // when smd_parameterized is false, so custom callers can retain the original
  // scalar surface functional.
  double dispersion_surface_coefficient{0.0};
  double repulsion_surface_coefficient{0.0};
  // Minnesota SMD solvent descriptors. n is the refractive index at 293 K;
  // alpha/beta are Abraham hydrogen-bond acidity/basicity; aromaticity and
  // halogenicity are fractions in [0,1] defined by the Minnesota descriptor
  // table; macroscopic_surface_tension is gamma in cal mol^-1 A^-2. When
  // smd_parameterized is true for an SMD request, alpha and beta must be
  // non-negative, gamma must be positive, and the two fractions must stay in
  // [0,1].
  double smd_refractive_index{1.0};
  double smd_hbond_acidity{0.0};
  double smd_hbond_basicity{0.0};
  double smd_aromaticity{0.0};
  double smd_halogenicity{0.0};
  double smd_macroscopic_surface_tension{0.0};
  bool smd_parameterized{false};
  // Inverse Debye length imported from an Amber XVV bulk state, in A^-1.
  // A zero value denotes a molecular solvent without ionic screening.
  double rism_inverse_debye_length{0.0};
  // Additional Amber XVV THERMO metadata. These values are retained for
  // thermodynamic correction work; rism_charge_smearing on the request is
  // the explicit value used by the current long-range solver.
  double rism_compressibility{0.0}; // A^3
  double rism_charge_smearing{0.0}; // A
  // Optional per-site k=0 corrections from Amber XVV, in native XVV units.
  // They are applied only when rism_apply_xvv_k0_correction is enabled.
  std::vector<double> rism_background_correction;
  std::vector<double> rism_delhv0;
  std::vector<double> rism_delhv0_dt;
  // Parent molecular species charge for each site, in elementary-charge
  // units. Required when applying an imported DELHV0 correction.
  std::vector<double> rism_species_charges;
  std::vector<RismSite> rism_sites;
  // Optional row-major site-site direct-correlation stencil coefficients for
  // multi-site 3D-RISM. Entry (s,t) multiplies the six-neighbour excess of
  // site t in the closure argument of site s. Coefficients are dimensionless.
  // An empty vector preserves the independent-site reference path; a populated
  // matrix must be N*N.
  std::vector<double> rism_direct_correlation;
  // Optional single-site real-space convolution kernel. Values are stored in
  // periodic row-major [z][y][x] order and must contain grid_points^3 entries
  // for the request. Coefficients are dimensionless; the kernel is applied to
  // the normalized density-bulk excess. An empty vector preserves the built-in
  // six-neighbour response.
  std::vector<double> rism_convolution_kernel;
  // Optional multi-site real-space convolution kernels. Values are stored in
  // row-major [target_site][source_site][z][y][x] order and must contain
  // site_count^2 * grid_points^3 entries. Coefficients are dimensionless, and
  // each pair kernel is applied to the normalized source-site excess (density
  // minus bulk, divided by bulk).
  std::vector<double> rism_site_convolution_kernels;
  // COSMO conductor charge/energy scaling is (epsilon-1)/(epsilon+offset).
  // The conventional COSMO value is 0.5; zero selects the C-PCM scaling.
  double cosmo_dielectric_offset{0.5};
  // Complete bulk susceptibility for the OrnsteinZernike equation, including
  // the intramolecular delta/shell contribution. Periodic integrated weights
  // [target][source][z][y][x], S*S*grid_points^3 entries. Smooth chi values
  // must already be multiplied by the cell volume; a unit delta has weight 1.
  // This is a response mapping c_source to h_target, not a density-excess kernel.
  std::vector<double> rism_bulk_susceptibility;
  // Optional MPI-distributed form of the same response. Values are laid out
  // [target][source][local_z][y][x] for the rank-local contiguous z slab.
  // The loader in rism_io.hpp fills the three metadata fields below. This
  // representation avoids retaining the complete S*S*N^3 host input on every
  // rank; it is accepted only by the distributed OZ backend.
  std::vector<double> rism_bulk_susceptibility_local;
  std::size_t rism_bulk_susceptibility_local_z_begin{0};
  std::size_t rism_bulk_susceptibility_local_z_extent{0};
  // Alternative to the full real-space weights above. Linear interpolation
  // in |k| is used; the table must cover every Cartesian FFT wave number.
  RismRadialSusceptibility rism_radial_susceptibility;
};

inline bool has_rism_direct_correlation(const SolventParameters& solvent) {
  return !solvent.rism_direct_correlation.empty();
}

inline bool has_rism_convolution_kernel(const SolventParameters& solvent) {
  return !solvent.rism_convolution_kernel.empty();
}

inline bool has_rism_site_convolution_kernels(const SolventParameters& solvent) {
  return !solvent.rism_site_convolution_kernels.empty();
}

inline double rism_direct_correlation_value(const SolventParameters& solvent,
                                            std::size_t row, std::size_t column,
                                            double fallback) {
  if (solvent.rism_direct_correlation.empty()) return fallback;
  const std::size_t site_count = solvent.rism_sites.size();
  if (site_count == 0 || row >= site_count || column >= site_count ||
      row > (std::numeric_limits<std::size_t>::max() - column) / site_count) {
    return fallback;
  }
  const std::size_t index = row * site_count + column;
  if (index >= solvent.rism_direct_correlation.size()) return fallback;
  return solvent.rism_direct_correlation[index];
}

enum class ModelKind { IEFPCM, COSMO, SMD, RISM3D };
// SurfaceChargeApproximation is a radial reference approximation.
// DenseCollocation discretizes IEFPCM's single/double-layer equation and
// COSMO's conductor equation; it requires O(surface_points^2) memory.
// MatrixFree uses the same collocation kernels with restarted GMRES and
// O(surface_points*restart) storage instead of a dense boundary matrix.
enum class ContinuumSolver { SurfaceChargeApproximation, DenseCollocation, MatrixFree };
// SWIG is an explicit Gaussian/switching discretization of the electrostatic
// atomic-sphere cavity. Its first reference implementation is Serial Dense.
enum class ContinuumCavity { HardSphere, SWIG };

struct SwigOptions {
  // Only the calibrated 302-point Lebedev rule is supported initially.
  std::size_t lebedev_points{302};
  // Matrix-free SWIG: solve its exposure-weighted single layer in symmetric
  // coordinates. Dielectric solves, observables and stopping norms are unchanged.
  bool reciprocal_cg{false};
  // Opt in to the isolated 302-point reference-sphere inverse in reciprocal CG.
  bool reference_sphere{false};
};

struct ContinuumIterationOptions {
  std::size_t max_iterations{400}; // Arnoldi steps per linear system
  std::size_t restart{30};
  double relative_tolerance{1e-10}; // checked against the original system
};

// Optional acceleration of the standard OZ closure iteration. Linear mixing
// retains the existing path; DIIS extrapolates damped iterates by their defects.
enum class RismAcceleration { LinearMixing, DIIS, Auto };
// Initial fields for the two displaced solves of a local, fixed-grid OZ Hessian.
enum class RismHessianSeed { Independent, CopyDirect, ReflectDirect, ClosureTransport, ProjectedClosure };
struct RismIterationOptions {
  RismAcceleration acceleration{RismAcceleration::Auto};
  std::size_t history{8}; // bounded to [2,16] when DIIS is selected
  std::size_t warmup{2}; // initial updates before extrapolation
  double regularization{1e-10}; // relative diagonal ridge of the residual Gram matrix
  double coefficient_limit{20.0}; // maximum coefficient L1 norm
  double restart_factor{5.0}; // clear history after accelerated residual growth
  RismHessianSeed hessian_seed{RismHessianSeed::Independent};
  // Evaluate the stationary OZ functional instead of its on-shell reduction.
  // Does not change convergence tests, densities or force accuracy.
  bool stationary_energy{false};
};

enum class DerivativeLevel { Energy, Gradient, Hessian };
// Provenance of a returned Cartesian Hessian.  AnalyticSurfaceApproximation
// is currently limited to fixed non-overlapping HardSphere tessellations;
// every other Hessian uses the portable central-difference reference path.
enum class HessianSource {
  NotRequested,
  AnalyticSurfaceApproximation,
  CentralDifferenceReference
};
enum class RismClosure { KH, HNC };
enum class RismEquation { ReferenceFunctional, OrnsteinZernike };
// Long-range Coulomb asymptotics for the non-periodic OZ grid. The CPU
// reference path separates the analytic tail from the FFT/direct convolution.
enum class RismLongRangeTreatment { Disabled, NeutralSolvent, IonicSolvent };
// Runtime path used for the selected long-range treatment. This is reported
// with the result so a scheduler or benchmark can distinguish FFT work from
// the finite real-space fallback used for a non-neutral solute.
enum class RismLongRangePath {
  Disabled,
  ReciprocalFFT,
  RealSpaceAsymptotic
};
// Parameterized SMD uses distinct intrinsic Coulomb and CDS radius tables.
// AtomProvided explicitly selects Atom::radius and the supplied probes instead.
enum class SmdRadiiMode { Intrinsic, AtomProvided };

struct SolvationRequest {
  Molecule molecule;
  SolventParameters solvent;
  ModelKind model{ModelKind::IEFPCM};
  DerivativeLevel derivatives{DerivativeLevel::Energy};
  std::size_t surface_points_per_atom{32};
  double grid_spacing{0.5};
  std::size_t grid_points{32};
  std::size_t max_iterations{200};
  double convergence_threshold{1e-8};
  RismClosure rism_closure{RismClosure::KH};
  double rism_mixing{0.5};
  double rism_bulk_density{1.0};
  double rism_correlation_length{1.5};
  // Dimensionless electrostatic penalty used by the legacy/reference
  // functional closure. The reference functional is a lightweight baseline
  // rather than the bulk-response OZ equation; keeping this coefficient in
  // the request makes its calibration and MPI/backend reproducibility
  // explicit. OZ uses the physical 1/kBT coupling and ignores this value.
  double rism_reference_electrostatic_scale{0.02};
  ParallelOptions parallel{};
  // When populated, this represents a complete all-electron density. It is
  // combined with nuclear charges; electrostatic_sources remains an explicit
  // override for fitted ESP or other external representations.
  std::vector<ElectronDensityPoint> electron_density;
  // Optional smooth density-weighted cavity correction for continuum models.
  // The default keeps the atom-centred cavity. Density is in electron/A^3;
  // the threshold and width control the logistic exterior fraction.
  bool use_density_cavity{false};
  double cavity_density_threshold{1e-3};
  double cavity_density_width{2e-4};
  // Optional radial isodensity surface reconstruction. It uses the same
  // positive electron-density quadrature and moves each atom-centred tessera
  // to the first outward threshold crossing. The weighted-area mode above
  // remains the default reference cavity when this flag is false.
  bool use_density_isosurface{false};
  std::size_t density_isosurface_samples{32};
  std::vector<ChargeSource> electrostatic_sources;
  // Use the coupled boundary equation by default. The radial surface-charge
  // reference approximation must be selected explicitly by its callers.
  ContinuumSolver continuum_solver{ContinuumSolver::MatrixFree};
  ContinuumIterationOptions continuum_iteration{};
  ContinuumCavity continuum_cavity{ContinuumCavity::HardSphere};
  SwigOptions swig{};
  // Standard 3D-RISM needs explicit sites and a complete bulk response. Missing
  // response data is an input error; it never selects the reference functional.
  RismEquation rism_equation{RismEquation::OrnsteinZernike};
  // Explicit short-distance regularization for Coulomb/LJ grid evaluation.
  // Below this radius the potential is held constant and its derivative is zero.
  double rism_minimum_distance{0.1}; // Angstrom
  SmdRadiiMode smd_radii_mode{SmdRadiiMode::Intrinsic};
  // Optional fixed-cavity electrostatic feedback samples in Angstrom.
  // MPI callers provide the same ordered list on every rank. Empty disables
  // sampling. RISM feedback is supported by the OrnsteinZernike equation.
  std::vector<Vec3> reaction_potential_points;
  RismIterationOptions rism_iteration{};
  RismLongRangeTreatment rism_long_range_treatment{
      RismLongRangeTreatment::Disabled};
  // Gaussian charge-smearing length eta in Angstrom for the analytic tail.
  double rism_charge_smearing{1.0};
  // Apply Amber XVV k=0/background correction data when present. This is
  // explicit because the correction changes the finite-grid OZ functional.
  bool rism_apply_xvv_k0_correction{false};
  // Center of the fixed cubic OZ grid in Angstrom. Default preserves the
  // origin-centered domain; geometry derivatives hold this center fixed.
  Vec3 rism_grid_center{};

  // Automatic acceleration applies only to OZ. A zero update or a
  // non-OZ reference functional retains the original linear iteration.
  bool uses_rism_diis() const noexcept {
    return rism_iteration.acceleration == RismAcceleration::DIIS ||
           (rism_iteration.acceleration == RismAcceleration::Auto &&
            rism_equation == RismEquation::OrnsteinZernike && rism_mixing > 0.);
  }
};

inline std::size_t electrostatic_source_count(const SolvationRequest& request) {
  if (!request.electrostatic_sources.empty()) return request.electrostatic_sources.size();
  if (!request.electron_density.empty()) {
    const auto maximum = std::numeric_limits<std::size_t>::max();
    // The count is also used during MPI request agreement, before local
    // validation can throw. Saturate rather than wrapping so an overflowing
    // rank participates in the same collective sequence and is rejected by
    // the subsequent collective pre-validation.
    if (request.molecule.atoms.size() >
        maximum - request.electron_density.size())
      return maximum;
    return request.molecule.atoms.size() + request.electron_density.size();
  }
  return request.molecule.atoms.size();
}

template <typename Function>
inline void for_each_electrostatic_source(const SolvationRequest& request, Function&& function) {
  if (!request.electrostatic_sources.empty()) {
    for (const auto& source : request.electrostatic_sources) function(source.position, source.charge);
    return;
  }
  if (!request.electron_density.empty()) {
    for (const auto& atom : request.molecule.atoms) {
      function(atom.position, static_cast<double>(atom.atomic_number));
    }
    for (const auto& point : request.electron_density) {
      function(point.position, -point.density * point.weight);
    }
    return;
  }
  for (const auto& atom : request.molecule.atoms) function(atom.position, atom.charge);
}

struct SolvationResult {
  double energy{0.0};
  std::vector<Vec3> gradient;
  // Row-major Cartesian Hessian with dimension (3*N_atoms) x (3*N_atoms).
  // It is populated for DerivativeLevel::Hessian requests; otherwise empty.
  std::vector<double> hessian;
  HessianSource hessian_source{HessianSource::NotRequested};
  std::vector<double> solvent_density;
  std::size_t iterations{0};
  double residual{0.0};
  bool converged{true};
  std::size_t global_grid_points{0};
  std::size_t grid_z_begin{0};
  std::size_t grid_z_extent{0};
  bool distributed{false};
  std::size_t density_site_count{1};
  // Dimensionless site-major c and h from the OrnsteinZernike solver. Legacy
  // reference requests leave these empty. Density is evaluated from closure g
  // directly; equals rho_site*(1+h) at convergence.
  std::vector<double> rism_direct_correlation;
  std::vector<double> rism_total_correlation;
  // eV per unit positive elementary charge, in the order requested above.
  // At fixed continuum cavity: dE_el/dq = phi; dE_el/dn = -phi for positive
  // electron number density. This excludes a density-dependent cavity/CDS
  // response and does not implement an electronic SCF or AO integration.
  std::vector<double> reaction_potential;
  // Base-geometry OZ iteration diagnostics; Hessian displacements are excluded.
  std::size_t rism_acceleration_steps{0};
  std::size_t rism_history_restarts{0};
  Vec3 grid_center{}; // physical center of the returned OZ grid, Angstrom
  RismLongRangePath rism_long_range_path{RismLongRangePath::Disabled};
  // Rank-local retained OZ response spectrum data only; excludes FFT/field
  // workspaces, input tables, DIIS and allocation overhead. CPU sparse real-
  // space convolution and non-OZ models report zero because they have no spectrum.
  std::size_t rism_response_spectrum_bytes{0};
  // Optional rank-local MatrixFree boundary timings. Disabled/non-MatrixFree
  // requests retain an unenabled zero record; this is not a total solve timer.
  ContinuumTimings continuum_timings{};
  SmdCdsExecution smd_cds_execution{};
  // Sums of nonlinear iteration counts over each side of a full OZ Hessian.
  std::size_t rism_hessian_plus_iterations{0}, rism_hessian_minus_iterations{0};
  double rism_hessian_max_residual{0.0};
  std::size_t rism_hessian_projected_starts{0}; // passed the nonlinear defect check
};

} // namespace libsolvent
