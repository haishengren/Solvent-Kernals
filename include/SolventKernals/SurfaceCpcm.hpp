#pragma once
#include "libsolvent/types.hpp"
#include <cstddef>
#include <span>
#include <vector>

namespace SolventKernals {
struct SurfaceCpcmResponse {
  std::vector<double> charges_e;
  double polarization_eV{}, relative_residual{};
  std::size_t iterations{};
};

// A geometry-specific CPU response to the *total* solute potential. The host
// owns its integral engine, SCF state and tessellation. One plan per worker:
// apply() recycles previous response directions and is not thread-safe.
class SurfaceCpcmPlan {
public:
  SurfaceCpcmPlan(const std::vector<libsolvent::Vec3>& centers_angstrom,
                  const std::vector<double>& gaussian_exponents_per_angstrom,
                  const std::vector<double>& exposures, double dielectric,
                  std::size_t history_size = 6);
  SurfaceCpcmResponse apply(const std::vector<double>& potential_eV_per_e,
                            double relative_tolerance = 1e-11);
  // A host can factor this symmetric scaled system once. The resulting
  // lower triangle (row-major) supplies a trial solution, checked against
  // the original operator with the same tolerance and CG correction as apply().
  std::span<const double> scaled_matrix() const { return matrix_; }
  std::size_t active_size() const { return active_.size(); }
  SurfaceCpcmResponse apply_factored(const std::vector<double>& potential_eV_per_e,
                                     double relative_tolerance,
                                     std::span<const double> lower);
private:
  using V = std::vector<double>;
  V matvec(const V& x) const;
  std::size_t count_, capacity_;
  double factor_;
  std::vector<std::size_t> active_;
  V scale_, matrix_;
  std::vector<V> history_, images_;
};
} // namespace SolventKernals
