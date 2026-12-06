#pragma once

#include "types.hpp"
#include <vector>

namespace libsolvent {

// Build a central-difference Hessian from the public energy/gradient solver.
//
// The request may name any model and backend supported by solve().  Each
// displaced request is evaluated with DerivativeLevel::Gradient, so the
// utility is also useful for auditing a model's exported Hessian against an
// independent reference.  Reaction-potential query points are cleared for
// the displaced solves because they do not change the solvation energy and
// would otherwise add unrelated output work to every displacement.
//
// The returned matrix is row-major with dimension (3*N_atoms)^2.  Central
// differences are projected onto their symmetric part before return.  This
// is a deliberately portable audit path. Current solve(request) Hessian
// requests also use a gradient central difference internally; a future
// analytic second-order path should be compared against this function before
// replacing that reference. Production callers should use solve(request) so
// they receive the model's normal result and diagnostics.
// In an MPI request every rank must call this function with the same request;
// the displaced solve remains collective in exactly the same way as solve().
// `displacement` is measured in Angstrom and must be finite and positive.
std::vector<double> finite_difference_hessian_reference(
    const SolvationRequest &request, double displacement = 2.0e-4);

} // namespace libsolvent
