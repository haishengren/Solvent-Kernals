#pragma once
#include "SolventKernals/OzTwoGrid.hpp"
#include "rism_oz_energy.hpp"
#include "rism_oz_depletion.hpp"
#include "rism_oz_mixing.hpp"

namespace libsolvent::detail::two_grid {
using Field = Kokkos::View<double *>;
using Range = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                                  Kokkos::IndexType<std::size_t>>;

// Borrow the FFT solver's resident fields before finalize() overwrites the
// potential with density. Both plans and the mixer live for the entire cycle.
struct Level {
  OzCorrelationWorkspace &solver;
  Field c, h, potential, tmp, scratch;
  OzDeviceMixing &mixer;
};

KOKKOS_INLINE_FUNCTION
double kh_direct(double b, double gamma) {
  const double a = b + gamma;
  return a < 0 ? Kokkos::expm1(a) - gamma : b;
}

// Cell centres lie at +/- 1/4 of a coarse step. Tensor cubic Lagrange
// interpolation with periodic neighbours, matching the FFT boundary.
inline void prolong(Field input, Field output, Field scratch, std::size_t n) {
  std::size_t stride = 1, size = input.size();
  for (int axis = 0; axis < 3; ++axis) {
    const Field dest = axis == 1 ? scratch : output;
    Kokkos::parallel_for(
        "oz_prolong", Range(0, size), KOKKOS_LAMBDA(std::size_t i) {
          const auto k = i / stride % n, j = i + (i / stride) * stride;
          const auto base = i - k * stride;
          const double a = input(base + ((k + n - 2) % n) * stride);
          const double b = input(base + ((k + n - 1) % n) * stride);
          const double c = input(i);
          const double d = input(base + ((k + 1) % n) * stride);
          const double e = input(base + ((k + 2) % n) * stride);
          dest(j) = (-5 * a + 35 * b + 105 * c - 7 * d) / 128;
          dest(j + stride) = (-7 * b + 105 * c + 35 * d - 5 * e) / 128;
        });
    input = dest;
    size *= 2;
    stride *= 2 * n;
  }
}

inline void reclose(Level fine, double kt, bool initial) {
  const auto c = fine.c, h = fine.h, u = fine.potential, shift = fine.tmp;
  Kokkos::parallel_for(
      "oz_reclose", Range(0, c.size()), KOKKOS_LAMBDA(std::size_t i) {
        const double gamma = initial ? shift(i) : h(i) - c(i) + shift(i);
        c(i) = kh_direct(-u(i) / kt, gamma);
      });
  fine.solver.apply_chi(c.data(), h.data());
}

inline void smooth(Level fine, double kt) {
  const auto c = fine.c, h = fine.h, u = fine.potential;
  Kokkos::parallel_for(
      "oz_smooth", Range(0, c.size()), KOKKOS_LAMBDA(std::size_t i) {
        c(i) = kh_direct(-u(i) / kt, h(i) - c(i));
      });
  fine.solver.apply_chi(c.data(), h.data());
}

inline Field restrict_defect(Level fine, double kt, std::size_t n) {
  const auto c = fine.c, h = fine.h, u = fine.potential;
  const auto m = 2 * n;
  Field defect("oz_restricted_defect", c.size() / 8);
  Kokkos::parallel_for(
      "oz_restrict", Range(0, defect.size()), KOKKOS_LAMBDA(std::size_t i) {
        // i/n/n includes the site index. Average conserves each site's
        // integral.
        const auto j = 2 * ((i / n / n * m + i / n % n) * m + i % n);
        double sum = 0;
        for (std::size_t k = 0; k < 8; ++k) {
          const auto p = j + k % 2 + m * (k / 2 % 2 + m * (k / 4));
          sum += kh_direct(-u(p) / kt, h(p) - c(p)) - c(p);
        }
        defect(i) = sum / 8;
      });
  return defect;
}

inline std::size_t correct(Level coarse, Field defect, double kt,
                           double tolerance, std::size_t limit) {
  const auto z = coarse.c, xz = coarse.h, u = coarse.potential;
  const auto gamma = coarse.scratch, residual = coarse.tmp;
  const double invalid = std::numeric_limits<double>::infinity();
  coarse.mixer.reset();
  Kokkos::deep_copy(z, 0.);
  std::size_t steps = 0;
  for (;;) {
    coarse.solver.apply_chi(z.data(), xz.data());
    if (steps == limit)
      break;
    double norm = 0;
    Kokkos::parallel_reduce(
        "oz_coarse_defect", Range(0, z.size()),
        KOKKOS_LAMBDA(std::size_t i, double &maximum) {
          const double b = -u(i) / kt;
          const double r =
              defect(i) - z(i) +
              (kh_direct(b, gamma(i) + xz(i) - z(i)) - kh_direct(b, gamma(i)));
          residual(i) = r;
          const double v = Kokkos::isfinite(r) ? Kokkos::fabs(r) : invalid;
          if (v > maximum)
            maximum = v;
        },
        Kokkos::Max<double>(norm));
    if (!std::isfinite(norm))
      throw std::runtime_error("Nonfinite coarse KH correction");
    if (norm <= tolerance)
      break;
    coarse.mixer.step(z, residual, norm);
    ++steps;
  }
  Kokkos::parallel_for(
      "oz_indirect_shift", Range(0, z.size()),
      KOKKOS_LAMBDA(std::size_t i) { xz(i) -= z(i); });
  return steps;
}

inline OzTwoGridEstimate cycle(Level coarse, Level fine,
                               const SolvationRequest &q, std::size_t limit) {
  const auto n = q.grid_points;
  const double kt = 8.617333262145e-5 * q.solvent.temperature;
  const auto gamma = coarse.scratch, cc = coarse.c, hc = coarse.h;
  Kokkos::parallel_for(
      "oz_indirect", Range(0, cc.size()),
      KOKKOS_LAMBDA(std::size_t i) { gamma(i) = hc(i) - cc(i); });
  prolong(gamma, fine.tmp, fine.scratch, n);
  reclose(fine, kt, true);
  smooth(fine, kt);
  std::size_t steps = 0;
  if (limit) {
    steps = correct(coarse, restrict_defect(fine, kt, n), kt,
                    q.convergence_threshold, limit);
    prolong(coarse.h, fine.tmp, fine.scratch, n);
    reclose(fine, kt, false);
  } else {
    smooth(fine, kt);
  }
  smooth(fine, kt);

  const auto c = fine.c, h = fine.h, u = fine.potential;
  const auto cells = 8 * n * n * n;
  Field rho("oz_two_grid_weights", q.solvent.rism_sites.size());
  auto host = Kokkos::create_mirror_view(rho);
  const double dv = std::pow(q.grid_spacing / 2, 3);
  for (std::size_t s = 0; s < rho.size(); ++s)
    host(s) = dv * q.solvent.rism_sites[s].bulk_density;
  Kokkos::deep_copy(rho, host);
  double energy = 0, moment = 0, norm = 0;
  Kokkos::parallel_reduce(
      "oz_fine_estimate", Range(0, c.size()),
      KOKKOS_LAMBDA(std::size_t i, double &e, double &m, double &maximum) {
        const double a = -u(i) / kt + (h(i) - c(i));
        const double g = a < 0 ? Kokkos::exp(a) : 1 + a;
        const double w = rho(i / cells);
        e += kt * w * oz_energy_integrand(h(i), c(i), 0, a, g, false, true);
        m += w * c(i);
        const double r = Kokkos::fabs(g - 1 - h(i));
        if (r > maximum)
          maximum = r;
      },
      energy, moment, Kokkos::Max<double>(norm));
  if (!std::isfinite(energy) || !std::isfinite(moment) || !std::isfinite(norm))
    throw std::runtime_error("Nonfinite fine KH estimate");
  const auto &base = coarse.solver.current();
  const double cubic = oz_depletion_volume(Kokkos::DefaultExecutionSpace{}, h, rho, cells, dv);
  return {energy, moment, norm, base.residual, base.iterations, steps, cubic};
}
} // namespace libsolvent::detail::two_grid
