#include "libsolvent/sasa.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>

namespace {
void close(double actual, double expected, double tolerance, const char* message) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
    throw std::runtime_error(message);
}
double& coordinate(libsolvent::Vec3& position, std::size_t axis) {
  return axis == 0 ? position.x : axis == 1 ? position.y : position.z;
}
double coordinate(const libsolvent::Vec3& position, std::size_t axis) {
  return axis == 0 ? position.x : axis == 1 ? position.y : position.z;
}
}

int main() {
  using namespace libsolvent;
  try {
    const double pi = std::numbers::pi;
    Molecule pair{.atoms = {{6, 0.0, 2.0, {0, 0, 0}},
                           {6, 0.0, 2.0, {2, 0, 0}}}, .bonds = {}};
    const auto spheres = weighted_sasa(pair, {2.0, 2.0}, 0.0);
    close(spheres.areas[0], 12 * pi, 1e-11, "two-sphere exposed area");
    close(spheres.areas[1], 12 * pi, 1e-11, "two-sphere exposed area");
    close(spheres.gradient[1].x, 4 * pi, 1e-11, "two-sphere area derivative");
    close(spheres.gradient[0].x, -4 * pi, 1e-11, "two-sphere area derivative");
    pair.atoms[1].position = {};
    const auto coincident = weighted_sasa(pair, {2.0, 2.0}, 0.0);
    close(coincident.weighted_area, 16 * pi, 1e-11, "coincident sphere union");
    if (coincident.differentiable)
      throw std::runtime_error("coincident boundaries must not report unique derivatives");
    pair.atoms[1].position.x = 4.0;
    if (weighted_sasa(pair, {2.0, 2.0}, 0.0).differentiable)
      throw std::runtime_error("tangent spheres must report the derivative boundary");

    std::mt19937_64 random(20261009);
    std::uniform_real_distribution<double> position(-3.0, 3.0);
    std::uniform_real_distribution<double> radius(0.8, 2.0);
    std::uniform_real_distribution<double> coefficient(-2.0, 3.0);
    double maximum_error = 0.0;
    constexpr double step = 1e-5;
    constexpr std::size_t cases = 40;
    for (std::size_t sample = 0; sample < cases; ++sample) {
      const std::size_t atoms = 4 + sample % 5;
      Molecule molecule;
      std::vector<double> radii, coefficients;
      for (std::size_t atom = 0; atom < atoms; ++atom) {
        molecule.atoms.push_back({6, 0.0, 1.0,
            {position(random), position(random), position(random)}});
        radii.push_back(radius(random));
        coefficients.push_back(coefficient(random));
      }
      const auto base = weighted_sasa(molecule, radii, 0.4, coefficients);
      if (!base.differentiable)
        throw std::runtime_error("random SAS geometry unexpectedly degenerate");
      const auto first = weighted_sasa(molecule, radii, 0.4, coefficients, 0, atoms / 2);
      const auto second = weighted_sasa(molecule, radii, 0.4, coefficients, atoms / 2, atoms);
      close(first.weighted_area + second.weighted_area, base.weighted_area,
            2e-11 * (1 + std::abs(base.weighted_area)), "SAS owner reduction");
      Vec3 total_gradient{};
      for (std::size_t atom = 0; atom < atoms; ++atom) {
        total_gradient += base.gradient[atom];
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const double derivative = coordinate(base.gradient[atom], axis);
          const double partitioned = coordinate(first.gradient[atom], axis) +
                                     coordinate(second.gradient[atom], axis);
          close(partitioned, derivative, 2e-11 * (1 + std::abs(derivative)),
                "SAS gradient owner reduction");
          auto plus = molecule, minus = molecule;
          coordinate(plus.atoms[atom].position, axis) += step;
          coordinate(minus.atoms[atom].position, axis) -= step;
          const double numerical =
              (weighted_sasa(plus, radii, 0.4, coefficients).weighted_area -
               weighted_sasa(minus, radii, 0.4, coefficients).weighted_area) / (2 * step);
          maximum_error = std::max(maximum_error, std::abs(numerical - derivative));
          close(derivative, numerical, 2e-6 * (1 + std::abs(numerical)),
                "SAS analytic gradient differs from energy finite difference");
        }
      }
      close(std::hypot(total_gradient.x, total_gradient.y, total_gradient.z),
            0.0, 2e-11, "SAS translation invariance");
    }
    std::cout << std::setprecision(12) << "SAS analytic validation passed, cases="
              << cases << ", max-gradient-fd-error=" << maximum_error << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "SAS validation failed: " << error.what() << '\n';
    return 2;
  }
}
