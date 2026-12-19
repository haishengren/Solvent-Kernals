#pragma once

#include <cstddef>
#include <string>
#include <vector>
#include "types.hpp"

namespace libsolvent {

// Load a whitespace-delimited multi-site periodic convolution kernel. Values
// are returned in the same [target][source][z][y][x] order used by
// SolventParameters::rism_site_convolution_kernels. Lines may contain a '#'
// comment suffix. The loader requires exactly site_count^2*grid_points^3
// finite values so malformed external databases fail before a solve starts.
std::vector<double> load_rism_site_convolution_kernels(
    const std::string& path, std::size_t site_count, std::size_t grid_points);

// Complete OZ bulk response, with the same target/source/periodic coordinate
// order. Allows one or more sites; grid_points is the actual extent (>=4).
// Values include cell-volume weights and the intramolecular contribution.
// Physical reciprocity is checked by validate_rism_request() using site densities.
std::vector<double> load_rism_bulk_susceptibility(
    const std::string& path, std::size_t site_count, std::size_t grid_points);

// MPI collective loader for a complete real-space OZ response. Rank root
// parses the file once, then sends each rank only its contiguous z slab. The
// returned values use [target][source][local_z][y][x] order and can be copied
// into SolventParameters::rism_bulk_susceptibility_local with
// apply_rism_bulk_susceptibility_local(). Non-root ranks may pass an empty
// path. The caller still supplies the same site count and grid dimension on
// every rank; because site densities are not loader arguments, the producer is
// responsible for density-weighted reciprocity across rank boundaries.
struct DistributedRismBulkSusceptibility {
  std::size_t site_count{0};
  std::size_t grid_points{0};
  std::size_t z_begin{0};
  std::size_t z_extent{0};
  std::vector<double> values;
};

DistributedRismBulkSusceptibility load_rism_bulk_susceptibility_mpi(
    const std::string& path, std::size_t site_count, std::size_t grid_points,
    int root = 0);

// Install a rank-local response returned by the collective loader. The full
// response vector is cleared so a distributed OZ request cannot accidentally
// retain both representations.
void apply_rism_bulk_susceptibility_local(
    SolventParameters& solvent,
    const DistributedRismBulkSusceptibility& response);
// Move-install variant for loader results. It avoids a second local
// S*S*local_z*N*N allocation while the request is being prepared.
void apply_rism_bulk_susceptibility_local(
    SolventParameters& solvent,
    DistributedRismBulkSusceptibility&& response);

// Metadata and response imported from an Amber XVV file (versions 1.000/1.001).
// Sites retain RHOV's multiplicity-weighted densities. Charge and QSPV are
// converted to elementary-charge units, epsilon to eV, Rmin/2 to sigma in
// Angstrom. For a single neutral species, roundoff-level QSPV and inverse
// Debye length are set to zero if the site-charge sum also vanishes.
struct AmberXvvData {
  double temperature{0.0};
  double dielectric{0.0};
  // THERMO compressibility in A^3 and charge-smearing length in A. These
  // values are retained separately from the request-level long-range option;
  // callers can choose when to apply the smearing to a solve.
  double compressibility{0.0};
  double charge_smearing{0.0};
  double radial_grid_spacing{0.0};
  double inverse_debye_length{0.0};
  std::vector<RismSite> sites;
  // Parent molecular species charge for each site, in elementary-charge
  // units. Amber uses this in its k=0 background correction.
  std::vector<double> species_charges;
  std::vector<std::size_t> multiplicities;
  std::vector<std::size_t> sites_per_species;
  RismRadialSusceptibility susceptibility;
  // Optional Amber k=0 corrections, in the native XVV internal units. They
  // are per solvent site and are applied by the OZ solver only after the
  // caller enables rism_apply_xvv_k0_correction.
  std::vector<double> background_correction;
  std::vector<double> delhv0;
  std::vector<double> delhv0_dt;
  std::string source_path;
  // Maximum original |rho_target*chi_target,source -
  // rho_source*chi_source,target| before the bounded import projection, in
  // A^-3. Small geometry/number roundoff in equivalent-site reduction can
  // produce a large relative error at an off-diagonal spectral zero.
  double reciprocity_max_absolute_error{0.0};
  // Maximum projected weighted change divided by that site's pair peak:
  // 0.5*|left-right| / max(1e-14 A^-3, max_k(|left_k|,|right_k|)).
  // This dimensionless diagnostic is not normalized by each local sample.
  double reciprocity_max_relative_correction{0.0};
};

// Parses fixed-width Fortran sections, validates dimensions, units and
// density-weighted reciprocity with bounded relative and pair-peak absolute
// import tolerance, then projects accepted pairs onto exact reciprocity.
// THERMO compressibility/smearing and optional
// k=0 correction arrays are retained in AmberXvvData; the caller must opt into
// the explicit OZ long-range treatment before solving an ionic request.
AmberXvvData load_amber_xvv(const std::string& path);

// Collective on MPI_COMM_WORLD, after MPI_Init. All ranks must pass the same
// valid root. Only root opens path; other ranks may pass an empty path. Uses
// typed, chunked broadcasts, with collective allocation/error checks.
// Non-MPI builds provide an explicit error instead of serial fallback.
AmberXvvData load_amber_xvv_mpi(const std::string& path, int root = 0);

// Applies the imported bulk state and sites to a solvent configuration.
// Does not change the solvent's continuum/SMD descriptors.
void apply_amber_xvv(SolventParameters& solvent, const AmberXvvData& data);

}  // namespace libsolvent
