#pragma once
#include <libsolvent/types.hpp>

namespace libsolvent::detail {
// Enforce Kokkos dispatch even when a canonical request uses backend=Auto.
SolvationResult solve_local_kokkos_rism(const SolvationRequest& request);
}
