#pragma once
#include <libsolvent/types.hpp>
#include <cstddef>
#include <memory>
#include <vector>

namespace SolventKernals::research {
enum class OzTangentSolver { SignedMINRES, DirectDIIS };
struct OzTangentOptions {
  double relative_tolerance{1e-10};
  std::size_t max_iterations{500};
  OzTangentSolver solver{OzTangentSolver::SignedMINRES};
};
struct OzTangentResult {
  std::vector<libsolvent::Vec3> hessian_vector; // eV/Å² times the input vector
  std::size_t iterations{}, response_applications{}; // each application is one χ convolution
  double relative_residual{}; // unmapped physical tangent equation, site-density weighted L2
};

// One converged KH/HNC state at fixed geometry, Cartesian grid, charges and
// bulk susceptibility. Call apply repeatedly before changing the geometry.
// Each instance owns its FFT plans and scratch and is used by one caller at a time.
class OzLinearResponse {
  struct Impl;
  std::unique_ptr<Impl> impl_;
public:
  explicit OzLinearResponse(const libsolvent::SolvationRequest&);
  ~OzLinearResponse();
  OzLinearResponse(OzLinearResponse&&) noexcept;
  OzLinearResponse& operator=(OzLinearResponse&&) noexcept;
  const libsolvent::SolvationResult& base() const;
  std::size_t responsive_cells() const; // field entries with closure slope != 1
  OzTangentResult apply(const std::vector<libsolvent::Vec3>& direction,
                        OzTangentOptions options = {});
};
}
