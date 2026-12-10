#pragma once
#include "libsolvent/types.hpp"

namespace libsolvent::detail {
// Optional instrumentation and traversal ablation for the numerical experiment.
struct SwigReciprocalWork {
  std::size_t active_points{}, cg_traversals{}, certificate_traversals{};
  std::size_t primal_steps{}, remainder_steps{};
  double relative_remainder{};
};
SolvationResult solve_swig_matrix_free_electrostatics(
    const SolvationRequest& request, bool with_gradient = false,
    bool fuse_reciprocal_rhs = true, SwigReciprocalWork* work = nullptr);
} // namespace libsolvent::detail
