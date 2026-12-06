#include <SolventKernals/HessianWork.hpp>
#include <SolventKernals/Cpu.hpp>
#include <SolventKernals/SolventKernals.hpp>
#include "hessian.hpp"
#include "hessian_displacement.hpp"
#include "libsolvent/validation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace SolventKernals {

HessianPlan::HessianPlan(SolvationRequest request, double displacement)
    : request_(std::move(request)), step_(displacement) {
  if (!std::isfinite(step_) || step_ <= 0 || !std::isfinite(2 * step_))
    throw std::invalid_argument("Hessian displacement and its double must be finite and positive");
  // Validate the geometry and final matrix dimensions before producing work.
  // The rank supplying the plan need not initialize a numerical runtime.
  request_.derivatives = DerivativeLevel::Hessian;
  libsolvent::validate_request(request_);
  if (request_.parallel.backend == ParallelBackend::MPI)
    throw std::invalid_argument("Hessian columns are independent local evaluations, not MPI requests");
  request_.derivatives = DerivativeLevel::Gradient;
  request_.reaction_potential_points.clear();
}

HessianColumn HessianPlan::evaluate_column(std::size_t index) const {
  if (index >= size()) throw std::out_of_range("Hessian column index outside 3N coordinates");
  auto displaced = request_;
  auto& coordinate = libsolvent::detail::cartesian_coordinate(
      displaced.molecule.atoms[index / 3].position, index % 3);
  const auto [positive, negative] = libsolvent::detail::displaced_coordinates(coordinate, step_);
  // Keep only the Cartesian gradient, not two sets of fluid or cavity fields.
  auto gradient_at = [&](double position) {
    coordinate = position;
    auto result = displaced.parallel.backend == ParallelBackend::Serial ?
                  evaluate_cpu(displaced) : evaluate(displaced);
    if (!result.converged)
      throw std::runtime_error("Hessian column requires two converged gradient solves");
    libsolvent::detail::validate_reference_gradient(result, displaced.molecule.atoms.size());
    return std::move(result.gradient);
  };
  const auto plus = gradient_at(positive);
  const auto minus = gradient_at(negative);
  HessianColumn column{index, std::vector<double>(size())};
  for (std::size_t row = 0; row < size(); ++row) {
    column.values[row] = libsolvent::detail::hessian_entry(
        plus[row / 3], minus[row / 3], row % 3, step_);
  }
  return column;
}

HessianAssembly::HessianAssembly(const HessianPlan& plan)
    : seen_(plan.size()), matrix_(plan.size() * plan.size()) {}

void HessianAssembly::add(std::size_t index, std::span<const double> values) {
  const auto n = seen_.size();
  if (finished_) throw std::logic_error("Hessian assembly has been finished");
  if (index >= n) throw std::out_of_range("Hessian column index outside 3N coordinates");
  if (seen_[index]) throw std::invalid_argument("duplicate Hessian column");
  if (values.size() != n) throw std::invalid_argument("Hessian column length must equal 3N");
  for (double x : values)
    if (!std::isfinite(x)) throw std::invalid_argument("Hessian column contains a non-finite entry");
  for (std::size_t row = 0; row < n; ++row) matrix_[row * n + index] = values[row];
  seen_[index] = 1;
}

std::vector<double> HessianAssembly::finish() {
  if (finished_) throw std::logic_error("Hessian assembly has been finished");
  if (std::find(seen_.begin(), seen_.end(), 0) != seen_.end())
    throw std::logic_error("Hessian assembly is missing columns");
  libsolvent::detail::symmetrize_hessian(matrix_, seen_.size());
  for (double x : matrix_)
    if (!std::isfinite(x)) throw std::overflow_error("non-finite symmetrized Hessian");
  finished_ = true;
  return std::move(matrix_);
}
} // namespace SolventKernals
