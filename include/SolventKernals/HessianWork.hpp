#pragma once

#include <libsolvent/types.hpp>
#include <cstddef>
#include <span>
#include <vector>

namespace SolventKernals {

// The transport payload: d(gradient)/dR_index before symmetrization, in
// eV/angstrom^2. Entries are in Cartesian atom-major (x, y, z) order.
struct HessianColumn {
  std::size_t index;
  std::vector<double> values;
};

// Each worker constructs its own plan from the same physical request and
// displacement (angstrom). Set request.parallel.backend to Serial for the
// standalone CPU, or Kokkos/Auto for the worker's host-initialized Kokkos
// runtime. An explicit accelerator must match that runtime. No communication
// takes place. The host owns assignment of column IDs and plan identity.
class HessianPlan {
 public:
  explicit HessianPlan(libsolvent::SolvationRequest request, double displacement = 2e-4);
  std::size_t size() const noexcept { return request_.molecule.atoms.size() * 3; }

  // Two gradient solves at +/- displacement for this coordinate. All
  // externally supplied charge and density samples stay fixed. The plan owns
  // its immutable request; it allocates no global square matrix.
  HessianColumn evaluate_column(std::size_t index) const;

 private:
  libsolvent::SolvationRequest request_;
  double step_;
};

// Use one assembly per physical request. Deliver exactly one column per ID,
// in any order. After finish() succeeds, the returned row-major matrix owns
// its storage and the assembly is closed. This is a finite-difference
// Hessian, even for models which also offer an analytic Hessian.
class HessianAssembly {
 public:
  explicit HessianAssembly(const HessianPlan& plan);
  void add(std::size_t index, std::span<const double> values);
  std::vector<double> finish();

 private:
  std::vector<unsigned char> seen_;
  std::vector<double> matrix_;
  bool finished_{false};
};

} // namespace SolventKernals
