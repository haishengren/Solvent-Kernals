#include "libsolvent/libsolvent.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

libsolvent::SolvationRequest dipole_request() {
  using namespace libsolvent;
  Molecule dipole{{{1, 0.5, 1.2, {0.0, 0.0, 0.0}},
                   // Keep expanded spheres disjoint so this fixture exercises
                   // the closed-form surface-approximation Hessian branch.
                   {1, -0.5, 1.2, {6.0, 0.0, 0.0}}}};
  SolvationRequest request{dipole, solvent_parameters("water"),
                           ModelKind::IEFPCM, DerivativeLevel::Hessian, 24};
  request.parallel.backend = ParallelBackend::Serial;
  request.continuum_solver = ContinuumSolver::SurfaceChargeApproximation;
  request.reaction_potential_points = {{0.2, 0.1, 0.0}, {0.9, -0.1, 0.0}};
  return request;
}

bool finite_symmetric(const std::vector<double>& hessian, std::size_t degrees,
                      double& asymmetry) {
  if (hessian.size() != degrees * degrees) return false;
  asymmetry = 0.0;
  for (std::size_t row = 0; row < degrees; ++row) {
    for (std::size_t column = 0; column < degrees; ++column) {
      const double value = hessian[row * degrees + column];
      if (!std::isfinite(value)) return false;
      asymmetry = std::max(
          asymmetry,
          std::abs(value - hessian[column * degrees + row]));
    }
  }
  return true;
}

}  // namespace

int main() {
  using namespace libsolvent;
  initialize_parallel();

  auto request = dipole_request();
  const auto before = request;
  const auto production = solve(request);
  const std::size_t degrees = request.molecule.atoms.size() * 3;
  double production_asymmetry = 0.0;
  if (!finite_symmetric(production.hessian, degrees, production_asymmetry)) {
    std::cerr << "production Hessian is not a finite square matrix\n";
    return 1;
  }
  if (production.hessian_source != HessianSource::AnalyticSurfaceApproximation) {
    std::cerr << "disjoint surface fixture did not select analytic Hessian\n";
    return 1;
  }
  if (production_asymmetry > 1.0e-12) {
    std::cerr << "production Hessian is not symmetric: "
              << production_asymmetry << '\n';
    return 1;
  }

  // The independent utility repeats the public gradient solve and therefore
  // remains a regression oracle if the production second-order path changes.
  // A different step tests local step-size stability rather than comparing a
  // matrix with itself at the same displacement.
  const auto reference = finite_difference_hessian_reference(request, 3.0e-4);
  double reference_asymmetry = 0.0;
  if (!finite_symmetric(reference, degrees, reference_asymmetry)) {
    std::cerr << "reference Hessian is not a finite square matrix\n";
    return 1;
  }
  if (reference_asymmetry > 1.0e-12) {
    std::cerr << "reference Hessian is not symmetric: "
              << reference_asymmetry << '\n';
    return 1;
  }
  double step_difference = 0.0;
  for (std::size_t index = 0; index < production.hessian.size(); ++index) {
    step_difference = std::max(
        step_difference,
        std::abs(production.hessian[index] - reference[index]));
  }
  if (step_difference > 5.0e-5) {
    std::cerr << "Hessian step-size regression exceeded tolerance: "
              << step_difference << '\n';
    return 1;
  }

  // Independently check the diagonal curvature against second differences of
  // energy.  This does not build the full mixed-coordinate tensor, but it
  // catches a wrong Coulomb-kernel sign or missing Phi*d2Phi term that a
  // gradient-difference comparison could share with the implementation.
  constexpr double energy_step = 3.0e-4;
  double energy_curvature_difference = 0.0;
  for (std::size_t degree = 0; degree < degrees; ++degree) {
    const std::size_t atom = degree / 3;
    const std::size_t axis = degree % 3;
    auto plus = request;
    auto minus = request;
    plus.derivatives = DerivativeLevel::Energy;
    minus.derivatives = DerivativeLevel::Energy;
    auto& plus_position = plus.molecule.atoms[atom].position;
    auto& minus_position = minus.molecule.atoms[atom].position;
    auto shift = [axis](Vec3& position, double amount) {
      if (axis == 0) position.x += amount;
      else if (axis == 1) position.y += amount;
      else position.z += amount;
    };
    shift(plus_position, energy_step);
    shift(minus_position, -energy_step);
    const double curvature =
        (solve(plus).energy - 2.0 * production.energy + solve(minus).energy) /
        (energy_step * energy_step);
    energy_curvature_difference = std::max(
        energy_curvature_difference,
        std::abs(curvature - production.hessian[degree * degrees + degree]));
  }
  if (energy_curvature_difference > 5.0e-5) {
    std::cerr << "energy curvature regression exceeded tolerance: "
              << energy_curvature_difference << '\n';
    return 1;
  }

  // The helper must not mutate derivative level or reaction-potential output
  // points on the caller's request.  Displaced requests clear query points
  // internally because those values do not enter the Hessian.
  bool same_queries = request.reaction_potential_points.size() ==
      before.reaction_potential_points.size();
  for (std::size_t index = 0; same_queries &&
       index < request.reaction_potential_points.size(); ++index) {
    const auto& lhs = request.reaction_potential_points[index];
    const auto& rhs = before.reaction_potential_points[index];
    same_queries = lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z;
  }
  if (request.derivatives != before.derivatives || !same_queries ||
      request.molecule.atoms[0].position.x !=
          before.molecule.atoms[0].position.x ||
      request.molecule.atoms[1].position.x !=
          before.molecule.atoms[1].position.x) {
    std::cerr << "Hessian helper mutated its input request\n";
    return 1;
  }

  bool rejected_invalid_step = false;
  try {
    (void)finite_difference_hessian_reference(request, 0.0);
  } catch (const std::invalid_argument&) {
    rejected_invalid_step = true;
  }
  if (!rejected_invalid_step) {
    std::cerr << "zero Hessian displacement was accepted\n";
    return 1;
  }

  // Intersecting expanded spheres are intentionally outside the closed-form
  // fixed-tessellation domain.  Verify that this non-smooth geometry is
  // labelled as the central-difference fallback instead of being reported as
  // an analytic second derivative.
  auto overlapping = dipole_request();
  overlapping.molecule.atoms[1].position.x = 1.4;
  const auto fallback = solve(overlapping);
  if (fallback.hessian_source != HessianSource::CentralDifferenceReference) {
    std::cerr << "overlapping surface fixture was mislabelled as analytic\n";
    return 1;
  }

  std::cout << "hessian-reference-contract=passed"
            << " production-elements=" << production.hessian.size()
            << " max-step-difference=" << step_difference
            << " max-energy-diagonal-difference=" << energy_curvature_difference
            << " production-asymmetry=" << production_asymmetry
            << " overlap-source=central-difference\n";
  return 0;
}
