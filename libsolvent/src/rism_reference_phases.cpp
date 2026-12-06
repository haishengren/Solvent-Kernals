#include "libsolvent/rism.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace libsolvent {
namespace {

std::size_t checked_cells(const RismReferencePhaseParameters &parameters) {
  if (parameters.grid_points == 0)
    throw std::invalid_argument("RISM reference phase grid_points must be positive");
  if (!std::isfinite(parameters.grid_spacing) || parameters.grid_spacing <= 0.0)
    throw std::invalid_argument(
        "RISM reference phase grid_spacing must be finite and positive");
  if (!std::isfinite(parameters.bulk_density) || parameters.bulk_density <= 0.0)
    throw std::invalid_argument(
        "RISM reference phase bulk_density must be finite and positive");
  if (!std::isfinite(parameters.site_charge) ||
      !std::isfinite(parameters.correlation_length) ||
      !std::isfinite(parameters.electrostatic_scale) ||
      !std::isfinite(parameters.mixing) ||
      !std::isfinite(parameters.convergence))
    throw std::invalid_argument("RISM reference phase parameters must be finite");
  if (parameters.correlation_length <= 0.0 ||
      parameters.electrostatic_scale < 0.0 || parameters.convergence <= 0.0)
    throw std::invalid_argument(
        "RISM reference phase correlation_length and convergence must be positive, "
        "and electrostatic_scale must be non-negative");
  if (parameters.mixing < 0.0 || parameters.mixing > 1.0)
    throw std::invalid_argument(
        "RISM reference phase mixing must be in [0,1]");
  switch (parameters.closure) {
    case RismClosure::KH:
    case RismClosure::HNC:
      break;
    default:
      throw std::invalid_argument("invalid RISM reference phase closure");
  }
  if (!std::isfinite(parameters.grid_center.x) ||
      !std::isfinite(parameters.grid_center.y) ||
      !std::isfinite(parameters.grid_center.z))
    throw std::invalid_argument(
        "RISM reference phase grid_center must be finite");
  if (parameters.max_iterations == 0)
    throw std::invalid_argument(
        "RISM reference phase max_iterations must be positive");
  const std::size_t n = parameters.grid_points;
  if (n > std::numeric_limits<std::size_t>::max() / n ||
      n * n > std::numeric_limits<std::size_t>::max() / n)
    throw std::length_error("RISM reference phase grid exceeds addressable storage");
  const double half_extent = 0.5 * static_cast<double>(n - 1) *
                             parameters.grid_spacing;
  const double cell_volume = parameters.grid_spacing * parameters.grid_spacing *
                             parameters.grid_spacing;
  if (!std::isfinite(half_extent) || !std::isfinite(cell_volume) ||
      cell_volume <= 0.0)
    throw std::invalid_argument(
        "RISM reference phase grid extent or cell volume is not representable");
  return n * n * n;
}

std::size_t grid_index(std::size_t x, std::size_t y, std::size_t z,
                       std::size_t n) {
  return (z * n + y) * n + x;
}

std::size_t periodic_neighbor(std::size_t coordinate, int delta,
                              std::size_t n) {
  const std::size_t magnitude =
      delta < 0 ? static_cast<std::size_t>(-(delta + 1)) + 1
                : static_cast<std::size_t>(delta);
  const std::size_t offset = magnitude % n;
  if (delta < 0)
    return offset <= coordinate ? coordinate - offset
                               : n - (offset - coordinate);
  return offset < n - coordinate ? coordinate + offset
                                 : offset - (n - coordinate);
}

void require_size(const std::vector<double> &values, std::size_t expected,
                  const char *name) {
  if (values.size() != expected)
    throw std::invalid_argument(std::string("RISM reference phase ") + name +
                                " has the wrong size");
}

void require_finite_values(const std::vector<double> &values,
                           const char *name, bool nonnegative = false) {
  for (const double value : values) {
    if (!std::isfinite(value) || (nonnegative && value < 0.0))
      throw std::invalid_argument(
          std::string("RISM reference phase ") + name +
          (nonnegative ? " must contain finite nonnegative values"
                       : " must contain finite values"));
  }
}

} // namespace

std::size_t rism_reference_grid_cells(
    const RismReferencePhaseParameters &parameters) {
  return checked_cells(parameters);
}

void rism_reference_potential(
    const RismReferencePhaseParameters &parameters,
    const std::vector<Vec3> &source_positions,
    const std::vector<double> &source_charges, std::vector<double> &potential) {
  const std::size_t cells = checked_cells(parameters);
  if (source_positions.size() != source_charges.size())
    throw std::invalid_argument(
        "RISM reference phase source positions and charges differ in size");
  for (std::size_t source = 0; source < source_positions.size(); ++source) {
    const auto &position = source_positions[source];
    if (!std::isfinite(position.x) || !std::isfinite(position.y) ||
        !std::isfinite(position.z) || !std::isfinite(source_charges[source]))
      throw std::invalid_argument(
          "RISM reference phase sources must contain finite values");
  }
  potential.assign(cells, 0.0);
  const std::size_t n = parameters.grid_points;
  const double h = parameters.grid_spacing;
  const double center = 0.5 * static_cast<double>(n - 1) * h;
  const double minimum_distance = 0.5 * h;
  for (std::size_t z = 0; z < n; ++z) {
    for (std::size_t y = 0; y < n; ++y) {
      for (std::size_t x = 0; x < n; ++x) {
        const Vec3 point{parameters.grid_center.x + static_cast<double>(x) * h - center,
                         parameters.grid_center.y + static_cast<double>(y) * h - center,
                         parameters.grid_center.z + static_cast<double>(z) * h - center};
        double value = 0.0;
        for (std::size_t source = 0; source < source_positions.size(); ++source)
          value += source_charges[source] /
                   std::max(norm(point - source_positions[source]),
                            minimum_distance);
        if (!std::isfinite(value))
          throw std::overflow_error(
              "RISM reference phase potential overflow");
        potential[grid_index(x, y, z, n)] = value;
      }
    }
  }
}

void rism_reference_response(
    const RismReferencePhaseParameters &parameters,
    const std::vector<double> &density, std::vector<double> &response) {
  const std::size_t cells = checked_cells(parameters);
  require_size(density, cells, "density");
  require_finite_values(density, "density", true);
  response.assign(cells, 0.0);
  const std::size_t n = parameters.grid_points;
  const double bulk = parameters.bulk_density;
  const double h = parameters.grid_spacing;
  const double correlation_length = std::max(parameters.correlation_length, h);
  const double weight =
      std::exp(-(h * h) / (2.0 * correlation_length * correlation_length)) / 6.0;
  for (std::size_t z = 0; z < n; ++z) {
    for (std::size_t y = 0; y < n; ++y) {
      for (std::size_t x = 0; x < n; ++x) {
        const std::size_t cell = grid_index(x, y, z, n);
        const double neighbour_excess =
            (density[grid_index(periodic_neighbor(x, -1, n), y, z, n)] +
             density[grid_index(periodic_neighbor(x, 1, n), y, z, n)] +
             density[grid_index(x, periodic_neighbor(y, -1, n), z, n)] +
             density[grid_index(x, periodic_neighbor(y, 1, n), z, n)] +
             density[grid_index(x, y, periodic_neighbor(z, -1, n), n)] +
             density[grid_index(x, y, periodic_neighbor(z, 1, n), n)] -
             6.0 * bulk) /
            bulk;
        response[cell] = weight * neighbour_excess;
        if (!std::isfinite(response[cell]))
          throw std::overflow_error(
              "RISM reference phase response overflow");
      }
    }
  }
}

RismReferenceClosureResult rism_reference_closure(
    const RismReferencePhaseParameters &parameters,
    const std::vector<double> &potential, std::vector<double> &density,
    std::vector<double> &response) {
  const std::size_t cells = checked_cells(parameters);
  require_size(potential, cells, "potential");
  require_size(density, cells, "density");
  require_finite_values(potential, "potential");
  require_finite_values(density, "density", true);
  response.assign(cells, 0.0);
  const std::size_t n = parameters.grid_points;
  const double bulk = parameters.bulk_density;
  const double h = parameters.grid_spacing;
  const double mixing = std::clamp(parameters.mixing, 0.0, 1.0);
  const double correlation_length = std::max(parameters.correlation_length, h);
  const double weight =
      std::exp(-(h * h) / (2.0 * correlation_length * correlation_length)) / 6.0;
  std::vector<double> next(cells, bulk);
  RismReferenceClosureResult result;
  for (std::size_t iteration = 0; iteration < parameters.max_iterations;
       ++iteration) {
    double residual = 0.0;
    for (std::size_t z = 0; z < n; ++z) {
      for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
          const std::size_t cell = grid_index(x, y, z, n);
          const double neighbour_excess =
              (density[grid_index(periodic_neighbor(x, -1, n), y, z, n)] +
               density[grid_index(periodic_neighbor(x, 1, n), y, z, n)] +
               density[grid_index(x, periodic_neighbor(y, -1, n), z, n)] +
               density[grid_index(x, periodic_neighbor(y, 1, n), z, n)] +
               density[grid_index(x, y, periodic_neighbor(z, -1, n), n)] +
               density[grid_index(x, y, periodic_neighbor(z, 1, n), n)] -
               6.0 * bulk) /
              bulk;
          const double correlation = weight * neighbour_excess;
          response[cell] = correlation;
          const double site_potential = parameters.site_charge * potential[cell];
          const double argument =
              std::clamp(-parameters.electrostatic_scale * site_potential * site_potential + correlation,
                         -50.0, 50.0);
          double ratio = 0.0;
          if (parameters.closure == RismClosure::HNC) {
            ratio = std::exp(argument);
          } else {
            ratio = argument < 0.0 ? std::exp(argument) : 1.0 + argument;
          }
          const double target = bulk * std::max(ratio, 0.0);
          next[cell] = (1.0 - mixing) * density[cell] + mixing * target;
          if (!std::isfinite(next[cell]))
            throw std::overflow_error(
                "RISM reference phase closure overflow");
          residual = std::max(residual, std::abs(next[cell] - density[cell]));
        }
      }
    }
    density.swap(next);
    result.iterations = iteration + 1;
    result.residual = residual;
    if (residual < parameters.convergence) {
      result.converged = true;
      break;
    }
  }
  return result;
}

double rism_reference_thermodynamics(
    const RismReferencePhaseParameters &parameters,
    const std::vector<double> &density) {
  const std::size_t cells = checked_cells(parameters);
  require_size(density, cells, "density");
  require_finite_values(density, "density", true);
  const double volume = parameters.grid_spacing * parameters.grid_spacing *
                        parameters.grid_spacing;
  double energy = 0.0;
  for (const double value : density)
    energy += 0.5 * (value - parameters.bulk_density) * volume;
  if (!std::isfinite(energy))
    throw std::overflow_error("RISM reference phase thermodynamics overflow");
  return energy;
}

} // namespace libsolvent
