#pragma once

#include "libsolvent/geometry.hpp"

namespace libsolvent::detail {

// Row-major collocation operators acting on integrated tessera charges.
// S has units A^-1; B = D*A is dimensionless. V is in e/A.
struct ContinuumBoundaryOperators {
  std::vector<double> single_layer;
  std::vector<double> double_layer_area;
  std::vector<double> potential;
};

ContinuumBoundaryOperators assemble_continuum_boundary(
    const SolvationRequest& request, const std::vector<SurfacePoint>& surface,
    bool with_double_layer);

// Contracts cV^T*dV - leftS^T*dS*q + leftB^T*dB*rightB directly
// into atom-coordinate derivatives. Areas, local radii and normals are held
// fixed: this is valid for a fixed exposed atomic-sphere tessellation.
struct ContinuumBoundaryGradientWeights {
  std::vector<double> potential_response;
  std::vector<double> single_layer_left;
  std::vector<double> charges;
  std::vector<double> double_layer_left;
  std::vector<double> double_layer_right;
};

std::vector<Vec3> contract_continuum_boundary_gradient(
    const SolvationRequest& request, const std::vector<SurfacePoint>& surface,
    const ContinuumBoundaryGradientWeights& weights, std::size_t begin = 0,
    std::size_t end = std::numeric_limits<std::size_t>::max());

// Electrostatic contribution only; SMD CDS and numerical derivative fallback
// are added by the common continuum model layer.
SolvationResult solve_matrix_free_continuum_electrostatics(
    const SolvationRequest& request, bool with_gradient);

} // namespace libsolvent::detail
