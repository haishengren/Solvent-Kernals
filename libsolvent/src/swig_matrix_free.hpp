#pragma once
#include "libsolvent/types.hpp"

namespace libsolvent::detail {
SolvationResult solve_swig_matrix_free_electrostatics(
    const SolvationRequest& request, bool with_gradient = false);
} // namespace libsolvent::detail
