#pragma once
#include <libsolvent/types.hpp>
#include <cstddef>
#include <vector>

namespace SolventKernals::research {
enum class CosmoFamilyStatus { TargetReached, RankLimit, SubspaceExhausted, NoPositiveMinorant };
struct CosmoFamilyOptions {
  // Uniform energy width (eV) for source charges q in units of e, ||q||_2 <= 1.
  double target_width_eV{1.e-5};
  std::size_t max_rank{128}; // number of solvent response directions, not queries
  double overlap_scale{2.0};
};
// Fixed density/charge patterns sampled by the host. Physical point charges
// are weights * a (positions.size() by mode_count, row-major). Weights need
// not be positive, normalized or independent. A fixed background can be one
// additional column whose coefficient is always 1.
struct CosmoSourceModes {
  std::vector<libsolvent::Vec3> positions;
  std::size_t mode_count{};
  std::vector<double> weights;
};
struct CosmoFamilyEstimate {
  double lower_eV{}, upper_eV{}, width_eV{};
  std::vector<double> potential_eV_per_e;  // derivative of upper_eV w.r.t. q
  std::vector<double> potential_error_bound_eV_per_e;
};
struct CosmoResponseFamily {
  CosmoFamilyStatus status{CosmoFamilyStatus::NoPositiveMinorant};
  std::size_t source_count{}, point_count{}, active_points{}, rank{}, pair_passes{};
  double spectral_floor{}, max_width_eV{};
  // Symmetric row-major matrices: U-W <= exact energy matrix <= U.
  // Energy = q^T U q (one half is already included). Width = q^T W q.
  std::vector<double> upper_matrix_eV, width_matrix_eV;
  CosmoFamilyEstimate evaluate(const std::vector<double>& q) const;
private:
  // Compact triangular square root of W for queries with cancelling charges.
  std::vector<double> width_root_;
  friend struct CosmoFamilyBuilder;
};

// The atoms define a fixed SWIG cavity. source_positions defines every source
// channel; no fixed background charges or external density are added to q.
// The returned object owns no Kokkos resources and needs no runtime to query.
CosmoResponseFamily build_cosmo_response_family(const libsolvent::SolvationRequest&,
    const std::vector<libsolvent::Vec3>& source_positions, CosmoFamilyOptions options={});
// Work in coefficient space directly; source_count equals modes.mode_count.
// Potentials returned by evaluate(a) are conjugate to a, not to individual points.
CosmoResponseFamily build_cosmo_response_family(const libsolvent::SolvationRequest&,
    const CosmoSourceModes& modes, CosmoFamilyOptions options={});
} // namespace SolventKernals::research
