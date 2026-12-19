#pragma once
#include "rism_oz_device_physics.hpp"
#include <KokkosFFT.hpp>
#include <numbers>

namespace libsolvent::detail::periodic {

// The regularised core must not enter the three face layers. This solver
// changes only the Coulomb boundary condition, not the solvent response.
inline void validate(const SolvationRequest &q, bool external = false) {
  if (q.grid_points < 8 || q.solvent.rism_inverse_debye_length != 0)
    throw std::invalid_argument(
        "Periodic KH needs at least 8 cells/axis and no ionic screening");
  const double bound =
      (0.5 * q.grid_points - 2.5) * q.grid_spacing - q.rism_minimum_distance;
  const auto centre = q.rism_grid_center;
  double sum = 0, abs_sum = 0;
  for_each_electrostatic_source(q, [&](const Vec3 &p, double charge) {
    if (charge == 0 && !external)
      return;
    if (std::max({std::abs(p.x - centre.x), std::abs(p.y - centre.y),
                  std::abs(p.z - centre.z)}) >= bound)
      throw std::invalid_argument(
          "Periodic KH charge too close to box face; increase the padding");
    sum += charge;
    abs_sum += std::abs(charge);
  });
  if (!external && std::abs(sum) > 1e-8 * std::max(1., abs_sum))
    throw std::invalid_argument("Periodic KH requires a neutral solute");
  sum = abs_sum = 0;
  for (const auto &site : q.solvent.rism_sites) {
    const double x = site.bulk_density * site.charge;
    sum += x;
    abs_sum += std::abs(x);
  }
  if (std::abs(sum) > 1e-8 * abs_sum)
    throw std::invalid_argument(
        "Periodic KH requires neutral bulk site densities");
}

using Exec = Kokkos::DefaultExecutionSpace;
using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
using Field = OzDevicePhysics::Field;

KOKKOS_INLINE_FUNCTION
double coefficient(std::size_t d) {
  return d == 1 ? 1.5 : d == 2 ? -0.15 : 1. / 90;
}

// Δ_open - Δ_periodic applied to the sampled molecular potential. Only
// neighbours crossing a face differ. Tabulate the 3 exterior layers once.
inline double boundary_rhs(Exec exec, const SolvationRequest &q,
                           const OzDevicePhysics &physics, Field phi,
                           Field rhs, Field external) {
  const std::size_t n = q.grid_points, plane = n * n, cells = plane * n;
  const double dx = q.grid_spacing, half = 0.5 * (n - 1) * dx;
  const auto centre = q.rism_grid_center;
  const auto sources = physics.sources();
  Field faces(
      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "oz_face_jumps"),
      18 * plane);
  Kokkos::parallel_for(
      "oz_face_jumps", Range(exec, 0, faces.size()),
      KOKKOS_LAMBDA(std::size_t i) {
        const auto axis = i / plane / 6, layer = i / plane % 3,
                   side = i / plane / 3 % 2;
        const auto a = i % n, b = i / n % n,
                   wrapped = side ? layer : n - 1 - layer;
        const double u = dx * a - half, v = dx * b - half;
        const double w = (side ? 1. : -1.) * (half + (layer + 1) * dx);
        const double x = centre.x + (axis == 0 ? w : u);
        const double y = centre.y + (axis == 0 ? u : axis == 1 ? w : v);
        const double z = centre.z + (axis == 2 ? w : v);
        const auto j = axis == 0   ? wrapped + n * (a + n * b)
                       : axis == 1 ? a + n * (wrapped + n * b)
                                   : a + n * (b + n * wrapped);
        if (external.size()) {
          faces(i) = external(cells + i) - phi(j);
          return;
        }
        double value = 0;
        for (std::size_t k = 0; k < sources.size(); ++k) {
          const auto s = sources(k);
          if (s.charge != 0)
            value += 14.3996454784255 * s.charge /
                     Kokkos::hypot(Kokkos::hypot(x - s.x, y - s.y), z - s.z);
        }
        faces(i) = value - phi(j);
      });
  double total = 0;
  Kokkos::parallel_reduce(
      "oz_surface_source", Range(exec, 0, cells),
      KOKKOS_LAMBDA(std::size_t i, double &sum) {
        const auto x = i % n, y = i / n % n, z = i / plane;
        double v = 0;
        for (int axis = 0; axis < 3; ++axis) {
          const auto k = axis == 0 ? x : axis == 1 ? y : z;
          const auto edge = k < n / 2 ? k : n - 1 - k;
          if (edge >= 3)
            continue;
          const auto j = (axis == 0 ? y : x) + n * (axis == 2 ? y : z);
          const auto base = j + plane * (6 * axis + (k < n / 2 ? 0 : 3));
          for (std::size_t d = edge + 1; d <= 3; ++d) {
            v += coefficient(d) * faces(base + (d - 1 - edge) * plane);
          }
        }
        rhs(i) = v;
        sum += phi(i);
      },
      total);
  return total / cells;
}

KOKKOS_INLINE_FUNCTION
double eigenvalue(std::size_t k, std::size_t n) {
  const double s = Kokkos::sin(std::numbers::pi * double(k) / double(n)),
               t = s * s;
  return -4 * t * (1 + t * (1. / 3 + t * 8. / 45));
}

// Reuse both FFT plans; only batch zero holds a scalar electrostatic field.
// The 1/dx^2 cancels between the difference and inverse Laplacian.
template <class Forward, class Backward, class Grid, class Spectrum>
void inverse_laplacian(Exec exec, std::size_t n, Grid input, Grid output,
                       Spectrum hat, Forward &forward, Backward &backward) {
  const auto nx = n / 2 + 1;
  KokkosFFT::execute(forward, input, hat);
  Kokkos::parallel_for(
      "oz_inverse_laplacian", Range(exec, 0, n * n * nx),
      KOKKOS_LAMBDA(std::size_t i) {
        const auto x = i % nx, y = i / nx % n, z = i / nx / n;
        if (i == 0)
          hat(0, 0, 0, 0) = 0.;
        else
          hat(0, z, y, x) /=
              eigenvalue(x, n) + eigenvalue(y, n) + eigenvalue(z, n);
      });
  KokkosFFT::execute(backward, hat, output);
}

template <class Forward, class Backward, class Grid, class Spectrum>
void correct(Exec exec, const SolvationRequest &q,
             const OzDevicePhysics &physics, Field phi, Field rhs, Grid input,
             Grid output, Spectrum hat, Forward &forward, Backward &backward,
             Field external = {}) {
  const std::size_t n = q.grid_points, cells = n * n * n;
  Kokkos::deep_copy(exec, rhs, 0.);
  const double mean = boundary_rhs(exec, q, physics, phi, rhs, external);
  inverse_laplacian(exec, n, input, output, hat, forward, backward);
  const auto potential = physics.potential();
  const auto sites = physics.sites();
  Kokkos::parallel_for(
      "oz_add_periodic_field", Range(exec, 0, potential.size()),
      KOKKOS_LAMBDA(std::size_t i) {
        potential(i) +=
            sites(i / cells).charge * (output.data()[i % cells] - mean);
      });
  exec.fence("OZ periodic potential ready");
}

// If P maps interior + exterior molecular samples to the periodic field,
// the derivative is P^T Q, not Q. The inverse periodic Laplacian is
// self-adjoint. Each exterior jump contributes with opposite signs to the
// exterior sample and the wrapped interior cell (possibly on several faces).
template <class Forward, class Backward, class Grid, class Spectrum>
Field adjoint(Exec exec, std::size_t n, Field charge, Field rhs, Grid input,
              Grid output, Spectrum hat, Forward &forward, Backward &backward) {
  const auto plane = n * n, cells = plane * n;
  Kokkos::deep_copy(exec, rhs, 0.);
  double total = 0.;
  Kokkos::parallel_reduce("oz_charge_rhs", Range(exec, 0, cells),
      KOKKOS_LAMBDA(std::size_t i, double &sum) {
        rhs(i) = charge(i);
        sum += charge(i);
      }, total);
  inverse_laplacian(exec, n, input, output, hat, forward, backward);
  Field result(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                  "oz_field_adjoint"), cells + 18 * plane);
  const double mean = total / cells;
  Kokkos::parallel_for("oz_transpose_jumps", Range(exec, 0, cells),
      KOKKOS_LAMBDA(std::size_t i) {
        const auto x = i % n, y = i / n % n, z = i / plane;
        double value = charge(i) - mean;
        for (int axis = 0; axis < 3; ++axis) {
          const auto k = axis == 0 ? x : axis == 1 ? y : z;
          const auto layer = k < n / 2 ? k : n - 1 - k;
          if (layer >= 3) continue;
          const auto stride = axis == 0 ? 1 : axis == 1 ? n : plane;
          const auto j = (axis == 0 ? y : x) + n * (axis == 2 ? y : z);
          const auto base = i - k * stride;
          double jump = 0.;
          for (std::size_t d = layer + 1; d <= 3; ++d) {
            const auto edge = d - layer - 1;
            const auto a = k < n / 2 ? n - 1 - edge : edge;
            jump += coefficient(d) * output.data()[base + a * stride];
          }
          const auto side = k < n / 2 ? 3 : 0;
          result(cells + j + plane * (6 * axis + side + layer)) = jump;
          value -= jump;
        }
        result(i) = value;
      });
  exec.fence("OZ field adjoint ready");
  return result;
}
} // namespace libsolvent::detail::periodic
