#pragma once

#include "libsolvent/types.hpp"

namespace libsolvent::detail {
// Only the outer public-operation packet has been agreed. Model-specific
// physical/input agreement remains the responsibility of each adapter.
// This is thread-local because nested solves and Hessian displacements run on
// the caller's thread; workers must not enter the MPI adapters.
extern thread_local bool solvation_operation_agreed;

// Common first packet for collective public entry points on MPI_COMM_WORLD:
// model, backend, RISM equation (or zero), continuum cavity, operation.
// Operations: solve=0, boundary calibration=1, CDS calibration=2,
// model object=3, owning OZ stage program construction=4, direct generic/MPI
// RISM solve=5, OZ stage execution=6, OZ stage restart=7, direct OZ solve=8,
// cached OZ run=9, remaining OZ stages run=10.
// Call before local validation or any adapter-specific collective. An active
// MPI runtime is required for a collective call; without it (or without an MPI
// build) this bridge is a no-op and the adapter retains its existing checks.
// An explicit MPI entry point calls this even if its request backend is Serial;
// other entry points call it only when they select distributed execution.
// The caller must obey MPI's thread support, including the initialization
// thread restriction for MPI_THREAD_FUNNELED. No thread is started here.
void agree_solvation_operation(const SolvationRequest &request,
                               unsigned operation);

class SolvationOperationScope final {
  bool previous_;

public:
  explicit SolvationOperationScope(bool agreed) noexcept
      : previous_(solvation_operation_agreed) {
    solvation_operation_agreed = previous_ || agreed;
  }
  ~SolvationOperationScope() noexcept {
    solvation_operation_agreed = previous_;
  }
  SolvationOperationScope(const SolvationOperationScope &) = delete;
  SolvationOperationScope &operator=(const SolvationOperationScope &) = delete;
  SolvationOperationScope(SolvationOperationScope &&) = delete;
  SolvationOperationScope &operator=(SolvationOperationScope &&) = delete;
};
} // namespace libsolvent::detail
