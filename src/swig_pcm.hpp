#pragma once

#include "libsolvent/swig.hpp"

namespace libsolvent::detail {

// Electrostatic energy, optional analytic geometry gradient and variational
// reaction-potential samples share the same state and adjoint. Public model
// dispatch adds the independent SMD CDS contribution and Hessian reference.
SolvationResult solve_swig_continuum_electrostatics(
    const SolvationRequest& request, bool with_gradient = false);

} // namespace libsolvent::detail
