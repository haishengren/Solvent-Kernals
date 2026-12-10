#pragma once

#include "types.hpp"

namespace libsolvent {

// Validate values shared by all model and backend entry points. Backend
// availability and RISM kernel shapes are checked by their adapters.
void validate_request(const SolvationRequest& request);

// Also used by direct RISM entry points regardless of request.model.
void validate_rism_iteration_options(const SolvationRequest& request);
void validate_rism_grid_options(const SolvationRequest& request);

} // namespace libsolvent
