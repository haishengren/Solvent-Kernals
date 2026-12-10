#pragma once
#include "CosmoResponseFamily.hpp"
#include <optional>

namespace SolventKernals::research {
// The family coefficients are (1,x); column 0 holds the fixed background.
// At fixed geometry, E_host(x)=constant+linear^T x+0.5*x^T hessian*x.
// Any conserved-charge constraints must already be built into the modes.
struct QuadraticChargeHost {
  double constant_eV{};
  std::vector<double> linear_eV, hessian_eV; // symmetric row-major Hessian
};
enum class CosmoEquilibriumStatus { Stable, NegativeCurvature, Inconclusive };
struct CosmoStableEquilibrium {
  double lower_eV{},upper_eV{},width_eV{},coefficient_error_radius{};
  std::vector<double> coefficients; // minimizing upper model; free coordinates x
};
struct CosmoEquilibriumResult {
  CosmoEquilibriumStatus status{CosmoEquilibriumStatus::Inconclusive};
  std::optional<CosmoStableEquilibrium> stable;
  std::vector<double> instability_direction; // unit vector in free coordinates
  double lower_curvature_eV{}, witness_curvature_eV{};
};
// Returns bounds for the exact *discrete* relaxed energy. NegativeCurvature
// supplies a direction along which the exact quadratic energy is unbounded below.
// Inconclusive includes a singular envelope or a missing positive spectral floor.
CosmoEquilibriumResult equilibrate_cosmo_charges(const CosmoResponseFamily&,
                                                  const QuadraticChargeHost&);
}
