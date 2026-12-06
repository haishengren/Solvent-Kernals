#pragma once
#include "types.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace libsolvent {
enum class RismOzResponsePath {
  RealSpaceConvolution,
  RadialReferenceDFT,
  BatchedFFT,
  DistributedFFT
};

// Response is one complete susceptibility application. FFT backends keep
// packing, forward transform, product, inverse transform and MPI transposes
// together so intermediate resident layouts and plans stay backend-owned.
enum class RismOzStage {
  Potential, Response, Closure, Mixing, Finalize, Complete, Failed
};

struct RismOzStageStatus {
  RismOzStage next_stage{RismOzStage::Potential};
  std::size_t iterations{0}, response_applications{0};
  std::uint64_t generation{0};
  double residual{std::numeric_limits<double>::infinity()};
  bool final_unmixed_evaluation{false}, converged{false};
};

// Host-copy view of the current correlation fields for task-runtime adapters.
// The vectors are snapshots: backend/device layouts and MPI slab ownership stay
// private to the stage program. c/h are available after Potential; density is
// exported after Finalize because device thermodynamics produces it there.
struct RismOzStageData {
  std::vector<double> direct_correlation;
  std::vector<double> total_correlation;
  std::vector<double> density;
  std::size_t iterations{0}, response_applications{0};
  double residual{std::numeric_limits<double>::infinity()};
  bool converged{false}, final_unmixed_evaluation{false};
};

// Owns an immutable request snapshot, workspace, FFT plans and resident
// buffers. Move-only; one caller at a time. Destroy before MPI/Kokkos shutdown.
// Construction, execute(), run() and restart() are collective on WORLD for
// MPI/active Auto requests. All ranks must use the same program generation
// and stage. Sequence all WORLD operations consistently across ranks and
// calling threads; separate programs do not create separate communicators.
// status()/response_path()/result() are local queries.
// A stage returns after its kernels complete; stage_data() is the host snapshot
// boundary for a task data adapter, never a serialized device
// pointer graph.
class RismOzStageProgram {
  struct Impl;
  std::unique_ptr<Impl> impl_;
  bool distributed_{false};
  std::array<unsigned long long, 4> dispatch_{};
  void advance(RismOzStage stage);

public:
  explicit RismOzStageProgram(const SolvationRequest &request);
  ~RismOzStageProgram();
  RismOzStageProgram(RismOzStageProgram &&) noexcept;
  RismOzStageProgram &operator=(RismOzStageProgram &&) noexcept;
  RismOzStageProgram(const RismOzStageProgram &) = delete;
  RismOzStageProgram &operator=(const RismOzStageProgram &) = delete;

  RismOzStageStatus status() const;
  // Copy current c/h/density fields into ordinary host vectors. This is the
  // adapter boundary for task data handles; it never exposes pointers or
  // backend-owned layouts.
  RismOzStageData stage_data() const;
  RismOzResponsePath response_path() const;
  void execute(RismOzStage stage);
  // Execute remaining stages and return the cached result. Finalize includes
  // thermodynamics, feedback, forces, export and optional numerical Hessian.
  // MPI ranks agree on program/generation/stage at entry once; internal
  // iteration counts then follow globally agreed closure defects and fixed
  // controls. Backend FFT, status, residual and DIIS collectives remain active.
  // All ranks must use run() together; do not mix it with execute() on peers.
  const SolvationResult &run();
  // Available only after Complete; invalidated by restart, move or destruction.
  const SolvationResult &result() const;
  // Same request, fresh iteration, retained plans/arrays. Failed is terminal.
  void restart();
};
} // namespace libsolvent
