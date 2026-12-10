#pragma once
#include "libsolvent/types.hpp"
#include <cstddef>
#include <optional>

namespace SolventKernals::research {

enum class CosmoBoundStatus { TargetReached, IterationLimit, NoPositiveMinorant };
struct CosmoEnergyWindow {
  double lower_eV{}, upper_eV{};
  // Evaluate this directly: subtraction of rounded endpoints loses tiny widths.
  double width_eV{};
};
struct CosmoBoundOptions {
  double target_width_eV{1e-6};      // width, not half-width
  std::size_t max_iterations{400};  // zero requests the initial trial alone
  double overlap_scale{2.0};        // a / median(1/(4 zeta_i^2)) over active sites
};
struct CosmoBoundResult {
  CosmoBoundStatus status{};
  std::optional<CosmoEnergyWindow> window;   // empty if the geometry bound fails
  double spectral_floor{};                  // dimensionless
  double overlap_length_squared{};          // a, in angstrom^2
  double normalized_residual{};             // actual, not CG's recursive estimate
  std::size_t active_points{}, iterations{}, gaussian_actions{};
};
// A separate energy-only experiment for a fixed Gaussian SWIG COSMO cavity.
// Endpoints evaluate an exact-arithmetic variational inequality in binary64;
// this API does not implement directed-rounding interval arithmetic.
CosmoBoundResult cosmo_energy_bound(const libsolvent::SolvationRequest& request,
                                    CosmoBoundOptions options = {});

} // namespace SolventKernals::research
