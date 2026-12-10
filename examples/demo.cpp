#include "libsolvent/libsolvent.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
  using namespace libsolvent;
  initialize_parallel();
  Molecule water{{{8, -0.834, 1.52, {0.0000, 0.0000, 0.0000}},
                  {1, 0.417, 1.20, {0.7572, 0.5860, 0.0000}},
                  {1, 0.417, 1.20, {-0.7572, 0.5860, 0.0000}}}};
  SolvationRequest request{water, solvent_parameters("water"), ModelKind::IEFPCM, DerivativeLevel::Gradient, 64};
  std::cout << std::setprecision(12);
  for (auto model : {ModelKind::IEFPCM, ModelKind::COSMO, ModelKind::SMD}) {
    request.model = model;
    const auto result = solve(request);
    std::cout << static_cast<int>(model) << " energy = " << result.energy
              << ", |g| = " << (result.gradient.empty() ? 0.0 : norm(result.gradient.front())) << "\n";
  }
  request.model = ModelKind::RISM3D;
  // This self-contained example has no external bulk response; select the
  // reference functional explicitly. Use rism_oz_demo for standard 3D-RISM.
  request.rism_equation = RismEquation::ReferenceFunctional;
  request.grid_points = 16;
  request.max_iterations = 400;
  request.rism_closure = RismClosure::KH;
  const auto rism = solve(request);
  double rism_gradient_norm = 0.0;
  for (const auto& value : rism.gradient) rism_gradient_norm += dot(value, value);
  rism_gradient_norm = std::sqrt(rism_gradient_norm);
  std::cout << "RISM ReferenceFunctional energy = " << rism.energy << ", iterations = " << rism.iterations
            << ", residual = " << rism.residual << ", |g| = " << rism_gradient_norm
            << ", converged = " << std::boolalpha << rism.converged << "\n";
  finalize_parallel();
}
