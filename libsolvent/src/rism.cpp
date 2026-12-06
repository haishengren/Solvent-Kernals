#include "rism_local.hpp"
#include "libsolvent/rism.hpp"
#include "libsolvent/parallel.hpp"
#include "libsolvent/validation.hpp"
#include "rism_radial_response.hpp"
#include "hessian.hpp"
#include "solvation_operation.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#include "rism_kokkos_policy.hpp"
#endif
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
#include <KokkosFFT.hpp>
#endif

namespace libsolvent {
namespace detail {
std::vector<Vec3> oz_gradient_from_density(const SolvationRequest&, const std::vector<double>&, std::size_t);
}
namespace {

struct GridSolve { double energy{0.0}; std::vector<double> density; std::size_t iterations{0}; double residual{0.0}; bool converged{false}; };

GridSolve solve_grid_multisite_serial(const SolvationRequest& request) {
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const double h = std::max(request.grid_spacing, 1e-3);
  const std::size_t total = n*n*n;
  const std::size_t site_count = request.solvent.rism_sites.size();
  const auto index = [n](std::size_t x, std::size_t y, std::size_t z) { return (z*n + y)*n + x; };
  const auto neighbour = [n](std::size_t i, int delta) {
    if (n == 0) return std::size_t{0};
    if (delta == 0) return i % n;
    const std::size_t magnitude = delta < 0
        ? static_cast<std::size_t>(-(delta + 1)) + 1
        : static_cast<std::size_t>(delta);
    const std::size_t offset = magnitude % n;
    if (delta < 0)
      return offset <= i ? i - offset : n - (offset - i);
    return offset < n - i ? i + offset : offset - (n - i);
  };
  const bool custom_kernels = has_rism_site_convolution_kernels(request.solvent);
  struct KernelTerm { std::size_t x, y, z; double weight; };
  std::vector<std::vector<KernelTerm>> custom_terms(site_count * site_count);
  if (custom_kernels) {
    for (std::size_t target_site = 0; target_site < site_count; ++target_site) {
      for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
        auto& terms = custom_terms[target_site * site_count + source_site];
        const std::size_t kernel_offset = (target_site * site_count + source_site) * total;
        for (std::size_t kz = 0; kz < n; ++kz) {
          for (std::size_t ky = 0; ky < n; ++ky) {
            for (std::size_t kx = 0; kx < n; ++kx) {
              const double weight = request.solvent.rism_site_convolution_kernels[
                  kernel_offset + index(kx, ky, kz)];
              if (weight != 0.0) terms.push_back({kx, ky, kz, weight});
            }
          }
        }
      }
    }
  }
  const double center = 0.5 * static_cast<double>(n-1) * h;
  std::vector<double> density(site_count*total, 0.0), next(site_count*total, 0.0);
  for (std::size_t site = 0; site < site_count; ++site) {
    const double bulk = std::max(request.solvent.rism_sites[site].bulk_density, 1e-12);
    std::fill(density.begin() + site*total, density.begin() + (site+1)*total, bulk);
    std::fill(next.begin() + site*total, next.begin() + (site+1)*total, bulk);
  }
  std::vector<double> electrostatic_potential(total, 0.0);
  for (std::size_t z = 0; z < n; ++z)
    for (std::size_t y = 0; y < n; ++y)
      for (std::size_t x = 0; x < n; ++x) {
        const std::size_t k = index(x, y, z);
        const Vec3 p{static_cast<double>(x) * h - center,
                     static_cast<double>(y) * h - center,
                     static_cast<double>(z) * h - center};
        for_each_electrostatic_source(
            request, [&](const Vec3 &position, double charge) {
              electrostatic_potential[k] +=
                  charge / std::max(norm(p - position), 0.5 * h);
            });
      }
  double global_residual = 0.0;
  std::size_t iterations = 0;
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
    global_residual = 0.0;
    for (std::size_t site = 0; site < site_count; ++site) {
      const auto& parameters = request.solvent.rism_sites[site];
      const double bulk = std::max(parameters.bulk_density, 1e-12);
      const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
      const double correlation_length = std::max(parameters.correlation_length, h);
      const double correlation_weight = std::exp(-(h*h) / (2.0*correlation_length*correlation_length)) / 6.0;
      const std::size_t offset = site*total;
      for (std::size_t z = 0; z < n; ++z) for (std::size_t y = 0; y < n; ++y) for (std::size_t x = 0; x < n; ++x) {
        const auto k = offset + index(x,y,z);
        const double potential = electrostatic_potential[index(x, y, z)];
        double correlation_term = 0.0;
        if (custom_kernels) {
          for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
            const double source_bulk = std::max(
                request.solvent.rism_sites[source_site].bulk_density, 1e-12);
            const std::size_t source_offset = source_site * total;
            const auto& terms = custom_terms[site * site_count + source_site];
            for (const auto& term : terms) {
              correlation_term += term.weight *
                  (density[source_offset + index((x + n - term.x) % n,
                                                 (y + n - term.y) % n,
                                                 (z + n - term.z) % n)] - source_bulk) /
                  source_bulk;
            }
          }
        } else if (has_rism_direct_correlation(request.solvent)) {
          for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
            const double source_bulk = std::max(
                request.solvent.rism_sites[source_site].bulk_density, 1e-12);
            const std::size_t source_offset = source_site * total;
            const double source_excess =
                (density[source_offset + index(neighbour(x, -1), y, z)] +
                 density[source_offset + index(neighbour(x, 1), y, z)] +
                 density[source_offset + index(x, neighbour(y, -1), z)] +
                 density[source_offset + index(x, neighbour(y, 1), z)] +
                 density[source_offset + index(x, y, neighbour(z, -1))] +
                 density[source_offset + index(x, y, neighbour(z, 1))] -
                 6.0 * source_bulk) / source_bulk;
            correlation_term += rism_direct_correlation_value(
                request.solvent, site, source_site, correlation_weight) * source_excess;
          }
        } else {
          const double neighbour_excess =
              (density[offset + index(neighbour(x, -1), y, z)] +
               density[offset + index(neighbour(x, 1), y, z)] +
               density[offset + index(x, neighbour(y, -1), z)] +
               density[offset + index(x, neighbour(y, 1), z)] +
               density[offset + index(x, y, neighbour(z, -1))] +
               density[offset + index(x, y, neighbour(z, 1))] -
               6.0 * bulk) / bulk;
          correlation_term = correlation_weight * neighbour_excess;
        }
        const double site_potential = parameters.charge * potential;
        const double argument = -request.rism_reference_electrostatic_scale * site_potential * site_potential + correlation_term;
        const double bounded = std::clamp(argument, -50.0, 50.0);
        const double ratio = request.rism_closure == RismClosure::HNC
            ? std::exp(bounded)
            : (bounded < 0.0 ? std::exp(std::clamp(bounded, -50.0, 0.0)) : 1.0 + bounded);
        const double target = bulk * std::max(ratio, 0.0);
        next[k] = (1.0-mixing)*density[k] + mixing*target;
        global_residual = std::max(global_residual, std::abs(next[k]-density[k]));
      }
    }
    density.swap(next);
    iterations = iter + 1;
    if (global_residual < request.convergence_threshold) break;
  }
  double energy = 0.0;
  for (std::size_t site = 0; site < site_count; ++site) {
    const double bulk = std::max(request.solvent.rism_sites[site].bulk_density, 1e-12);
    const std::size_t offset = site*total;
    for (std::size_t k = 0; k < total; ++k) energy += 0.5*(density[offset+k]-bulk)*h*h*h;
  }
  return {energy, std::move(density), iterations, global_residual, global_residual < request.convergence_threshold};
}

GridSolve solve_grid_serial(const SolvationRequest& request) {
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const double h = std::max(request.grid_spacing, 1e-3);
  const double bulk = std::max(request.rism_bulk_density, 1e-12);
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const double correlation_length = std::max(request.rism_correlation_length, h);
  const double correlation_weight = std::exp(-(h*h) / (2.0*correlation_length*correlation_length)) / 6.0;
  const bool custom_kernel = has_rism_convolution_kernel(request.solvent);
  const std::size_t total = n*n*n;
  const auto index = [n](std::size_t x, std::size_t y, std::size_t z) { return (z*n + y)*n + x; };
  const auto neighbour = [n](std::size_t i, int delta) {
    if (n == 0) return std::size_t{0};
    if (delta == 0) return i % n;
    const std::size_t magnitude = delta < 0
        ? static_cast<std::size_t>(-(delta + 1)) + 1
        : static_cast<std::size_t>(delta);
    const std::size_t offset = magnitude % n;
    if (delta < 0)
      return offset <= i ? i - offset : n - (offset - i);
    return offset < n - i ? i + offset : offset - (n - i);
  };
  struct KernelTerm { std::size_t x, y, z; double weight; };
  std::vector<KernelTerm> custom_terms;
  if (custom_kernel) {
    custom_terms.reserve(request.solvent.rism_convolution_kernel.size());
    for (std::size_t kz = 0; kz < n; ++kz) {
      for (std::size_t ky = 0; ky < n; ++ky) {
        for (std::size_t kx = 0; kx < n; ++kx) {
          const double weight = request.solvent.rism_convolution_kernel[index(kx, ky, kz)];
          if (weight != 0.0) custom_terms.push_back({kx, ky, kz, weight});
        }
      }
    }
  }
  const double center = 0.5 * static_cast<double>(n-1) * h;
  std::vector<double> density(total, bulk), next(total, bulk);
  std::vector<double> electrostatic_potential(total, 0.0);
  for (std::size_t z = 0; z < n; ++z)
    for (std::size_t y = 0; y < n; ++y)
      for (std::size_t x = 0; x < n; ++x) {
        const std::size_t k = index(x, y, z);
        const Vec3 p{static_cast<double>(x) * h - center,
                     static_cast<double>(y) * h - center,
                     static_cast<double>(z) * h - center};
        for_each_electrostatic_source(
            request, [&](const Vec3 &position, double charge) {
              electrostatic_potential[k] +=
                  charge / std::max(norm(p - position), 0.5 * h);
            });
      }
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
    double residual = 0.0;
    for (std::size_t z = 0; z < n; ++z) for (std::size_t y = 0; y < n; ++y) for (std::size_t x = 0; x < n; ++x) {
      const auto k = index(x,y,z);
      const double potential = electrostatic_potential[k];
      const double reduced_potential = request.rism_reference_electrostatic_scale * potential * potential;
      double correlation_term = 0.0;
      if (custom_kernel) {
        // The supplied kernel is periodic and stored in [z][y][x] order.
        // Applying it to density-bulk keeps the kernel's units explicit and
        // permits arbitrary finite-support or dense periodic kernels.
        for (const auto& term : custom_terms) {
          correlation_term += term.weight *
              (density[index((x + n - term.x) % n, (y + n - term.y) % n,
                            (z + n - term.z) % n)] - bulk);
        }
        correlation_term /= bulk;
      } else {
        const double neighbour_excess =
            (density[index(neighbour(x,-1),y,z)] + density[index(neighbour(x,1),y,z)] +
             density[index(x,neighbour(y,-1),z)] + density[index(x,neighbour(y,1),z)] +
             density[index(x,y,neighbour(z,-1))] + density[index(x,y,neighbour(z,1))] - 6.0*bulk) / bulk;
        correlation_term = correlation_weight * neighbour_excess;
      }
      const double closure_argument = -reduced_potential + correlation_term;
      const double target_ratio = request.rism_closure == RismClosure::HNC
          ? std::exp(std::clamp(closure_argument, -50.0, 50.0))
          : (closure_argument < 0.0 ? std::exp(std::clamp(closure_argument, -50.0, 0.0)) : 1.0 + closure_argument);
      const double target = bulk * std::max(target_ratio, 0.0);
      next[k] = (1.0-mixing)*density[k] + mixing*target;
      residual = std::max(residual, std::abs(next[k]-density[k]));
    }
    density.swap(next);
    if (residual < request.convergence_threshold || iter + 1 == request.max_iterations) {
      double energy = 0.0;
      for (double value : density) energy += 0.5 * (value-bulk) * h*h*h;
      return {energy, std::move(density), iter+1, residual, residual < request.convergence_threshold};
    }
  }
  return {};
}

#ifdef LIBSOLVENT_HAS_KOKKOS
KOKKOS_INLINE_FUNCTION std::size_t periodic_neighbor(std::size_t i, int delta, std::size_t n) {
  if (n == 0) return 0;
  if (delta == 0) return i % n;
  const std::size_t magnitude = delta < 0
      ? static_cast<std::size_t>(-(delta + 1)) + 1
      : static_cast<std::size_t>(delta);
  const std::size_t offset = magnitude % n;
  if (delta < 0)
    return offset <= i ? i - offset : n - (offset - i);
  return offset < n - i ? i + offset : offset - (n - i);
}

KOKKOS_INLINE_FUNCTION std::size_t grid_index(std::size_t x, std::size_t y, std::size_t z,
                                               std::size_t n) {
  return (z * n + y) * n + x;
}

GridSolve solve_grid_multisite_kokkos(const SolvationRequest& request) {
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const std::size_t total = n*n*n;
  const std::size_t site_count = request.solvent.rism_sites.size();
  const double h = std::max(request.grid_spacing, 1e-3);
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const bool hnc_closure = request.rism_closure == RismClosure::HNC;
  const double center = 0.5 * static_cast<double>(n-1) * h;
#ifndef LIBSOLVENT_HAS_KOKKOS_FFT
  const bool custom_pair_kernel = has_rism_site_convolution_kernels(request.solvent);
#endif
  Kokkos::View<double**> density("multisite_rism_density", site_count, total);
  Kokkos::View<double**> next("multisite_rism_density_next", site_count, total);
  Kokkos::View<double*> site_charge("rism_site_charge", site_count);
  Kokkos::View<double*> site_bulk("rism_site_bulk", site_count);
  Kokkos::View<double*> site_correlation_weight("rism_site_correlation_weight", site_count);
  Kokkos::View<double*> direct_correlation(
      "rism_direct_correlation", has_rism_direct_correlation(request.solvent)
          ? site_count * site_count : 0);
  auto h_charge = Kokkos::create_mirror_view(site_charge);
  auto h_bulk = Kokkos::create_mirror_view(site_bulk);
  auto h_weight = Kokkos::create_mirror_view(site_correlation_weight);
  for (std::size_t site = 0; site < site_count; ++site) {
    h_charge(site) = request.solvent.rism_sites[site].charge;
    h_bulk(site) = std::max(request.solvent.rism_sites[site].bulk_density, 1e-12);
    const double correlation_length = std::max(request.solvent.rism_sites[site].correlation_length, h);
    h_weight(site) = std::exp(-(h*h) / (2.0*correlation_length*correlation_length)) / 6.0;
  }
  Kokkos::deep_copy(site_charge, h_charge); Kokkos::deep_copy(site_bulk, h_bulk);
  Kokkos::deep_copy(site_correlation_weight, h_weight);
  if (has_rism_direct_correlation(request.solvent)) {
    auto h_direct = Kokkos::create_mirror_view(direct_correlation);
    for (std::size_t index = 0; index < site_count * site_count; ++index)
      h_direct(index) = request.solvent.rism_direct_correlation[index];
    Kokkos::deep_copy(direct_correlation, h_direct);
  }
#ifndef LIBSOLVENT_HAS_KOKKOS_FFT
  Kokkos::View<std::size_t*> pair_kernel_offsets;
  Kokkos::View<std::size_t*> pair_kernel_x;
  Kokkos::View<std::size_t*> pair_kernel_y;
  Kokkos::View<std::size_t*> pair_kernel_z;
  Kokkos::View<double*> pair_kernel_weights;
  if (custom_pair_kernel) {
    const std::size_t pair_count = site_count * site_count;
    std::vector<std::size_t> offsets(pair_count + 1, 0);
    std::vector<std::size_t> kernel_x;
    std::vector<std::size_t> kernel_y;
    std::vector<std::size_t> kernel_z;
    std::vector<double> kernel_weights;
    kernel_x.reserve(request.solvent.rism_site_convolution_kernels.size());
    kernel_y.reserve(request.solvent.rism_site_convolution_kernels.size());
    kernel_z.reserve(request.solvent.rism_site_convolution_kernels.size());
    kernel_weights.reserve(request.solvent.rism_site_convolution_kernels.size());
    for (std::size_t pair = 0; pair < pair_count; ++pair) {
      const std::size_t offset = pair * total;
      for (std::size_t z = 0; z < n; ++z) {
        for (std::size_t y = 0; y < n; ++y) {
          for (std::size_t x = 0; x < n; ++x) {
            const double weight = request.solvent.rism_site_convolution_kernels[
                offset + (z * n + y) * n + x];
            if (weight != 0.0) {
              kernel_x.push_back(x);
              kernel_y.push_back(y);
              kernel_z.push_back(z);
              kernel_weights.push_back(weight);
            }
          }
        }
      }
      offsets[pair + 1] = kernel_weights.size();
    }
    pair_kernel_offsets = Kokkos::View<std::size_t*>("rism_pair_kernel_offsets", offsets.size());
    pair_kernel_x = Kokkos::View<std::size_t*>("rism_pair_kernel_x", kernel_x.size());
    pair_kernel_y = Kokkos::View<std::size_t*>("rism_pair_kernel_y", kernel_y.size());
    pair_kernel_z = Kokkos::View<std::size_t*>("rism_pair_kernel_z", kernel_z.size());
    pair_kernel_weights = Kokkos::View<double*>("rism_pair_kernel_weights", kernel_weights.size());
    auto h_offsets = Kokkos::create_mirror_view(pair_kernel_offsets);
    auto h_x = Kokkos::create_mirror_view(pair_kernel_x);
    auto h_y = Kokkos::create_mirror_view(pair_kernel_y);
    auto h_z = Kokkos::create_mirror_view(pair_kernel_z);
    auto h_weights = Kokkos::create_mirror_view(pair_kernel_weights);
    for (std::size_t i = 0; i < offsets.size(); ++i) h_offsets(i) = offsets[i];
    for (std::size_t i = 0; i < kernel_weights.size(); ++i) {
      h_x(i) = kernel_x[i];
      h_y(i) = kernel_y[i];
      h_z(i) = kernel_z[i];
      h_weights(i) = kernel_weights[i];
    }
    Kokkos::deep_copy(pair_kernel_offsets, h_offsets);
    Kokkos::deep_copy(pair_kernel_x, h_x);
    Kokkos::deep_copy(pair_kernel_y, h_y);
    Kokkos::deep_copy(pair_kernel_z, h_z);
    Kokkos::deep_copy(pair_kernel_weights, h_weights);
  }
#endif
  Kokkos::parallel_for("libsolvent::multisite_rism_initialize", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, site_count*total),
                       KOKKOS_LAMBDA(const std::size_t linear) {
    const std::size_t site = linear / total;
    const std::size_t k = linear % total;
    density(site,k) = site_bulk(site);
    next(site,k) = site_bulk(site);
  });
  const std::size_t nsource = electrostatic_source_count(request);
  Kokkos::View<double*> atom_x("multisite_atom_x", nsource), atom_y("multisite_atom_y", nsource);
  Kokkos::View<double*> atom_z("multisite_atom_z", nsource), atom_q("multisite_atom_q", nsource);
  auto hx = Kokkos::create_mirror_view(atom_x); auto hy = Kokkos::create_mirror_view(atom_y);
  auto hz = Kokkos::create_mirror_view(atom_z); auto hq = Kokkos::create_mirror_view(atom_q);
  std::size_t source_index = 0;
  for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
    hx(source_index) = position.x; hy(source_index) = position.y;
    hz(source_index) = position.z; hq(source_index) = charge; ++source_index;
  });
  Kokkos::deep_copy(atom_x, hx); Kokkos::deep_copy(atom_y, hy);
  Kokkos::deep_copy(atom_z, hz); Kokkos::deep_copy(atom_q, hq);
  // The electrostatic potential depends only on the fixed solute geometry.
  // Build it once and reuse it across all nonlinear iterations and solvent
  // sites; recomputing the source sum inside the update kernel scales the
  // dominant source loop with the iteration count for no physical benefit.
  Kokkos::View<double*> electrostatic_potential(
      "multisite_rism_electrostatic_potential", total);
  Kokkos::parallel_for(
      "libsolvent::multisite_rism_potential",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                          Kokkos::IndexType<std::size_t>>(0, total),
      KOKKOS_LAMBDA(const std::size_t k) {
        const std::size_t z = k / (n * n);
        const std::size_t y = (k / n) % n;
        const std::size_t x = k % n;
        const double px = static_cast<double>(x) * h - center;
        const double py = static_cast<double>(y) * h - center;
        const double pz = static_cast<double>(z) * h - center;
        double value = 0.0;
        for (std::size_t atom = 0; atom < atom_x.extent(0); ++atom) {
          const double dx = px - atom_x(atom), dy = py - atom_y(atom),
                       dz = pz - atom_z(atom);
          const double radius = Kokkos::sqrt(dx * dx + dy * dy + dz * dz +
                                             1.0e-16);
          value += atom_q(atom) / (radius > 0.5 * h ? radius : 0.5 * h);
        }
        electrostatic_potential(k) = value;
      });
  const std::size_t tile = detail::rism_tile_edge<3>(request.parallel.tile_size);
  using Policy = Kokkos::MDRangePolicy<Kokkos::Rank<4>, Kokkos::IndexType<std::size_t>>;
  Policy policy({0, 0, 0, 0},
                {static_cast<long long>(site_count), static_cast<long long>(n),
                 static_cast<long long>(n), static_cast<long long>(n)},
                {1, static_cast<long long>(tile), static_cast<long long>(tile),
                 static_cast<long long>(tile)});
  double residual = 0.0;
  std::size_t iterations = 0;
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
    Kokkos::parallel_for("libsolvent::multisite_rism_update", policy,
      KOKKOS_LAMBDA(const std::size_t site, const std::size_t x, const std::size_t y, const std::size_t z) {
        const std::size_t k = (z*n+y)*n+x;
        const double bulk = site_bulk(site);
        const double potential = electrostatic_potential(k);
        double correlation_term = 0.0;
#ifndef LIBSOLVENT_HAS_KOKKOS_FFT
        if (custom_pair_kernel) {
          for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
            const double source_bulk = site_bulk(source_site);
            const std::size_t pair = site * site_count + source_site;
            for (std::size_t term = pair_kernel_offsets(pair);
                 term < pair_kernel_offsets(pair + 1); ++term) {
              const std::size_t sx = (x + n - pair_kernel_x(term)) % n;
              const std::size_t sy = (y + n - pair_kernel_y(term)) % n;
              const std::size_t sz = (z + n - pair_kernel_z(term)) % n;
              correlation_term += pair_kernel_weights(term) *
                  (density(source_site, grid_index(sx, sy, sz, n)) - source_bulk) /
                  source_bulk;
            }
          }
        } else
#endif
        if (direct_correlation.extent(0) > 0) {
          for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
            const double source_bulk = site_bulk(source_site);
            const double source_excess =
              (density(source_site,grid_index(periodic_neighbor(x,-1,n),y,z,n)) +
               density(source_site,grid_index(periodic_neighbor(x,1,n),y,z,n)) +
               density(source_site,grid_index(x,periodic_neighbor(y,-1,n),z,n)) +
               density(source_site,grid_index(x,periodic_neighbor(y,1,n),z,n)) +
               density(source_site,grid_index(x,y,periodic_neighbor(z,-1,n),n)) +
               density(source_site,grid_index(x,y,periodic_neighbor(z,1,n),n)) -
               6.0*source_bulk) / source_bulk;
            correlation_term += direct_correlation(site * site_count + source_site) * source_excess;
          }
        } else {
          const double neighbour_excess =
            (density(site,grid_index(periodic_neighbor(x,-1,n),y,z,n)) + density(site,grid_index(periodic_neighbor(x,1,n),y,z,n)) +
             density(site,grid_index(x,periodic_neighbor(y,-1,n),z,n)) + density(site,grid_index(x,periodic_neighbor(y,1,n),z,n)) +
             density(site,grid_index(x,y,periodic_neighbor(z,-1,n),n)) + density(site,grid_index(x,y,periodic_neighbor(z,1,n),n)) - 6.0*bulk) / bulk;
          correlation_term = site_correlation_weight(site) * neighbour_excess;
        }
        const double argument = -request.rism_reference_electrostatic_scale*(site_charge(site)*potential)*(site_charge(site)*potential) + correlation_term;
        const double bounded = argument < -50.0 ? -50.0 : (argument > 50.0 ? 50.0 : argument);
        const double ratio = hnc_closure ? Kokkos::exp(bounded) : (bounded < 0.0 ? Kokkos::exp(bounded) : 1.0+bounded);
        const double target = bulk * (ratio > 0.0 ? ratio : 0.0);
        next(site,k) = (1.0-mixing)*density(site,k) + mixing*target;
      });
    double iteration_residual = 0.0;
    Kokkos::parallel_reduce("libsolvent::multisite_rism_residual", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, site_count*total),
      KOKKOS_LAMBDA(const std::size_t linear, double& value) {
        const std::size_t site = linear / total, k = linear % total;
        value = Kokkos::max(value, Kokkos::abs(next(site,k)-density(site,k)));
      }, Kokkos::Max<double>(iteration_residual));
    residual = iteration_residual;
    std::swap(density, next);
    iterations = iter + 1;
    if (residual < request.convergence_threshold) break;
  }
  double energy = 0.0;
  Kokkos::parallel_reduce("libsolvent::multisite_rism_energy", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, site_count*total),
    KOKKOS_LAMBDA(const std::size_t linear, double& value) {
      const std::size_t site = linear / total, k = linear % total;
      value += 0.5*(density(site,k)-site_bulk(site))*h*h*h;
    }, energy);
  Kokkos::fence();
  auto host_density = Kokkos::create_mirror_view(density);
  Kokkos::deep_copy(host_density, density);
  std::vector<double> result_density(site_count*total);
  for (std::size_t site = 0; site < site_count; ++site)
    for (std::size_t k = 0; k < total; ++k) result_density[site*total+k] = host_density(site,k);
  return {energy, std::move(result_density), iterations, residual, residual < request.convergence_threshold};
}

#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
GridSolve solve_grid_multisite_kokkos_fft(const SolvationRequest& request) {
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const std::size_t total = n * n * n;
  const std::size_t site_count = request.solvent.rism_sites.size();
  const double h = std::max(request.grid_spacing, 1e-3);
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const bool hnc_closure = request.rism_closure == RismClosure::HNC;
  const double center = 0.5 * static_cast<double>(n - 1) * h;
  const bool custom_kernels = has_rism_site_convolution_kernels(request.solvent);
  Kokkos::DefaultExecutionSpace execution_space{};
  using Complex = Kokkos::complex<double>;
  using View3D = Kokkos::View<Complex***>;
  using View4D = Kokkos::View<Complex****>;
  using View5D = Kokkos::View<Complex*****>;
  using Axes3D = KokkosFFT::axis_type<3>;

  Kokkos::View<double**> density("multisite_fft_density", site_count, total);
  Kokkos::View<double**> next("multisite_fft_density_next", site_count, total);
  Kokkos::View<double*> site_charge("multisite_fft_charge", site_count);
  Kokkos::View<double*> site_bulk("multisite_fft_bulk", site_count);
  Kokkos::View<double*> site_correlation_weight("multisite_fft_correlation_weight", site_count);
  Kokkos::View<double*> direct_correlation(
      "multisite_fft_direct_correlation",
      has_rism_direct_correlation(request.solvent) ? site_count * site_count : 0);
  auto h_charge = Kokkos::create_mirror_view(site_charge);
  auto h_bulk = Kokkos::create_mirror_view(site_bulk);
  auto h_weight = Kokkos::create_mirror_view(site_correlation_weight);
  for (std::size_t site = 0; site < site_count; ++site) {
    const auto& parameters = request.solvent.rism_sites[site];
    h_charge(site) = parameters.charge;
    h_bulk(site) = std::max(parameters.bulk_density, 1e-12);
    const double correlation_length = std::max(parameters.correlation_length, h);
    h_weight(site) = std::exp(-(h * h) / (2.0 * correlation_length * correlation_length)) / 6.0;
  }
  Kokkos::deep_copy(site_charge, h_charge);
  Kokkos::deep_copy(site_bulk, h_bulk);
  Kokkos::deep_copy(site_correlation_weight, h_weight);
  if (has_rism_direct_correlation(request.solvent)) {
    auto h_direct = Kokkos::create_mirror_view(direct_correlation);
    for (std::size_t index = 0; index < site_count * site_count; ++index)
      h_direct(index) = request.solvent.rism_direct_correlation[index];
    Kokkos::deep_copy(direct_correlation, h_direct);
  }
  const bool coupled = has_rism_direct_correlation(request.solvent);
  Kokkos::parallel_for(
      "libsolvent::multisite_fft_initialize", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, site_count * total),
      KOKKOS_LAMBDA(const std::size_t linear) {
        const std::size_t site = linear / total;
        const std::size_t k = linear % total;
        density(site, k) = site_bulk(site);
        next(site, k) = site_bulk(site);
      });

  const std::size_t nsource = electrostatic_source_count(request);
  Kokkos::View<double*> atom_x("multisite_fft_atom_x", nsource);
  Kokkos::View<double*> atom_y("multisite_fft_atom_y", nsource);
  Kokkos::View<double*> atom_z("multisite_fft_atom_z", nsource);
  Kokkos::View<double*> atom_q("multisite_fft_atom_q", nsource);
  auto hx = Kokkos::create_mirror_view(atom_x);
  auto hy = Kokkos::create_mirror_view(atom_y);
  auto hz = Kokkos::create_mirror_view(atom_z);
  auto hq = Kokkos::create_mirror_view(atom_q);
  std::size_t source_index = 0;
  for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
    hx(source_index) = position.x;
    hy(source_index) = position.y;
    hz(source_index) = position.z;
    hq(source_index) = charge;
    ++source_index;
  });
  Kokkos::deep_copy(atom_x, hx);
  Kokkos::deep_copy(atom_y, hy);
  Kokkos::deep_copy(atom_z, hz);
  Kokkos::deep_copy(atom_q, hq);
  Kokkos::View<double*> electrostatic_potential(
      "multisite_fft_electrostatic_potential", total);
  Kokkos::parallel_for(
      "libsolvent::multisite_fft_potential",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                          Kokkos::IndexType<std::size_t>>(0, total),
      KOKKOS_LAMBDA(const std::size_t k) {
        const std::size_t z = k / (n * n);
        const std::size_t y = (k / n) % n;
        const std::size_t x = k % n;
        const double px = static_cast<double>(x) * h - center;
        const double py = static_cast<double>(y) * h - center;
        const double pz = static_cast<double>(z) * h - center;
        double value = 0.0;
        for (std::size_t atom = 0; atom < atom_x.extent(0); ++atom) {
          const double dx = px - atom_x(atom), dy = py - atom_y(atom),
                       dz = pz - atom_z(atom);
          const double radius = Kokkos::sqrt(dx * dx + dy * dy + dz * dz +
                                             1.0e-16);
          value += atom_q(atom) / (radius > 0.5 * h ? radius : 0.5 * h);
        }
        electrostatic_potential(k) = value;
      });

  View3D kernel;
  View3D kernel_hat;
  if (!custom_kernels) {
    kernel = View3D("multisite_fft_kernel", n, n, n);
    kernel_hat = View3D("multisite_fft_kernel_hat", n, n, n);
  }
  View5D pair_kernel;
  View5D pair_kernel_hat;
  if (custom_kernels) {
    pair_kernel = View5D("multisite_fft_pair_kernel", site_count, site_count, n, n, n);
    pair_kernel_hat = View5D("multisite_fft_pair_kernel_hat", site_count, site_count, n, n, n);
  }
  const std::size_t tile = detail::rism_tile_edge<3>(request.parallel.tile_size);
  using KernelPolicy = Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::size_t>>;
  KernelPolicy kernel_policy(
      {0, 0, 0}, {static_cast<long long>(n), static_cast<long long>(n), static_cast<long long>(n)},
      {static_cast<long long>(tile), static_cast<long long>(tile), static_cast<long long>(tile)});
  using Plan3D = KokkosFFT::Plan<decltype(execution_space), View3D, View3D, 3>;
  std::unique_ptr<Plan3D> kernel_plan;
  using Plan5D = KokkosFFT::Plan<decltype(execution_space), View5D, View5D, 3>;
  std::unique_ptr<Plan5D> pair_kernel_plan;
  if (custom_kernels) {
    auto host_pair_kernel = Kokkos::create_mirror_view(pair_kernel);
    for (std::size_t target_site = 0; target_site < site_count; ++target_site) {
      for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
        const std::size_t offset = (target_site * site_count + source_site) * total;
        for (std::size_t z = 0; z < n; ++z) {
          for (std::size_t y = 0; y < n; ++y) {
            for (std::size_t x = 0; x < n; ++x) {
              host_pair_kernel(target_site, source_site, x, y, z) = Complex(
                  request.solvent.rism_site_convolution_kernels[offset + (z * n + y) * n + x], 0.0);
            }
          }
        }
      }
    }
    Kokkos::deep_copy(pair_kernel, host_pair_kernel);
    pair_kernel_plan = std::make_unique<Plan5D>(
        execution_space, pair_kernel, pair_kernel_hat, KokkosFFT::Direction::forward,
        Axes3D{-3, -2, -1});
    pair_kernel_plan->execute_impl(pair_kernel, pair_kernel_hat);
  } else {
    Kokkos::parallel_for(
        "libsolvent::multisite_fft_kernel_init", kernel_policy,
        KOKKOS_LAMBDA(const std::size_t x, const std::size_t y, const std::size_t z) {
          const bool x_neighbour = y == 0 && z == 0 && (x == 1 || x == n - 1);
          const bool y_neighbour = x == 0 && z == 0 && (y == 1 || y == n - 1);
          const bool z_neighbour = x == 0 && y == 0 && (z == 1 || z == n - 1);
          kernel(x, y, z) = Complex((x_neighbour || y_neighbour || z_neighbour) ? 1.0 / 6.0 : 0.0, 0.0);
        });
    double kernel_sum = 0.0;
    Kokkos::parallel_reduce(
        "libsolvent::multisite_fft_kernel_sum", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, total),
        KOKKOS_LAMBDA(const std::size_t linear, double& value) {
          const std::size_t z = linear / (n * n);
          const std::size_t y = (linear / n) % n;
          const std::size_t x = linear % n;
          value += kernel(x, y, z).real();
        },
        kernel_sum);
    Kokkos::parallel_for(
        "libsolvent::multisite_fft_kernel_normalize", kernel_policy,
        KOKKOS_LAMBDA(const std::size_t x, const std::size_t y, const std::size_t z) {
          kernel(x, y, z) = Complex(kernel(x, y, z).real() / kernel_sum, 0.0);
        });
    kernel_plan = std::make_unique<Plan3D>(
        execution_space, kernel, kernel_hat, KokkosFFT::Direction::forward,
        Axes3D{-3, -2, -1});
    kernel_plan->execute_impl(kernel, kernel_hat);
  }

  View4D field("multisite_fft_field", site_count, n, n, n);
  View4D field_hat("multisite_fft_field_hat", site_count, n, n, n);
  View4D convolution_hat("multisite_fft_convolution_hat", site_count, n, n, n);
  View4D convolution("multisite_fft_convolution", site_count, n, n, n);
  View5D pair_convolution_hat;
  View5D pair_convolution;
  if (custom_kernels) {
    pair_convolution_hat = View5D(
        "multisite_fft_pair_convolution_hat", site_count, site_count, n, n, n);
    pair_convolution = View5D(
        "multisite_fft_pair_convolution", site_count, site_count, n, n, n);
  }
  using Plan4D = KokkosFFT::Plan<decltype(execution_space), View4D, View4D, 3>;
  Plan4D field_plan(execution_space, field, field_hat, KokkosFFT::Direction::forward,
                   Axes3D{-3, -2, -1});
  Plan4D convolution_plan(execution_space, convolution_hat, convolution,
                          KokkosFFT::Direction::backward, Axes3D{-3, -2, -1});
  std::unique_ptr<Plan5D> pair_convolution_plan;
  if (custom_kernels) {
    pair_convolution_plan = std::make_unique<Plan5D>(
        execution_space, pair_convolution_hat, pair_convolution,
        KokkosFFT::Direction::backward, Axes3D{-3, -2, -1});
  }
  using GridPolicy = Kokkos::MDRangePolicy<Kokkos::Rank<4>, Kokkos::IndexType<std::size_t>>;
  GridPolicy grid_policy(
      {0, 0, 0, 0},
      {static_cast<long long>(site_count), static_cast<long long>(n), static_cast<long long>(n),
       static_cast<long long>(n)},
      {1, static_cast<long long>(tile), static_cast<long long>(tile), static_cast<long long>(tile)});

  double residual = 0.0;
  std::size_t iterations = 0;
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
    Kokkos::parallel_for(
        "libsolvent::multisite_fft_field_pack", grid_policy,
        KOKKOS_LAMBDA(const std::size_t site, const std::size_t x, const std::size_t y,
                      const std::size_t z) {
          const std::size_t k = (z * n + y) * n + x;
          field(site, x, y, z) = Complex(density(site, k) - site_bulk(site), 0.0);
        });
    field_plan.execute_impl(field, field_hat);
    if (custom_kernels) {
      using PairGridPolicy = Kokkos::MDRangePolicy<Kokkos::Rank<5>, Kokkos::IndexType<std::size_t>>;
      PairGridPolicy pair_grid_policy(
          {0, 0, 0, 0, 0},
          {static_cast<long long>(site_count), static_cast<long long>(site_count),
           static_cast<long long>(n), static_cast<long long>(n), static_cast<long long>(n)},
          {1, 1, static_cast<long long>(tile), static_cast<long long>(tile),
           static_cast<long long>(tile)});
      Kokkos::parallel_for(
          "libsolvent::multisite_fft_pair_frequency_product", pair_grid_policy,
          KOKKOS_LAMBDA(const std::size_t target_site, const std::size_t source_site,
                        const std::size_t x, const std::size_t y, const std::size_t z) {
            pair_convolution_hat(target_site, source_site, x, y, z) =
                field_hat(source_site, x, y, z) * pair_kernel_hat(target_site, source_site, x, y, z);
          });
      pair_convolution_plan->execute_impl(pair_convolution_hat, pair_convolution);
    } else {
      Kokkos::parallel_for(
          "libsolvent::multisite_fft_frequency_product", grid_policy,
          KOKKOS_LAMBDA(const std::size_t site, const std::size_t x, const std::size_t y,
                        const std::size_t z) {
            // Keep one transformed convolution per source site. The coupled
            // matrix is applied once in the real-space closure update below;
            // this preserves the same source-site normalization as the CPU
            // six-neighbour reference while retaining batched FFT transforms.
            convolution_hat(site, x, y, z) = field_hat(site, x, y, z) * kernel_hat(x, y, z);
          });
      convolution_plan.execute_impl(convolution_hat, convolution);
    }

    Kokkos::parallel_for(
        "libsolvent::multisite_fft_grid_update", grid_policy,
        KOKKOS_LAMBDA(const std::size_t site, const std::size_t x, const std::size_t y,
                      const std::size_t z) {
          const std::size_t k = (z * n + y) * n + x;
          const double bulk = site_bulk(site);
          const double potential = electrostatic_potential(k);
          double correlation_term = 0.0;
          if (custom_kernels) {
            for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
              correlation_term += pair_convolution(site, source_site, x, y, z).real() /
                                  site_bulk(source_site);
            }
          } else if (coupled) {
            for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
              correlation_term += direct_correlation(site * site_count + source_site) *
                                  (6.0 * convolution(source_site, x, y, z).real() /
                                   site_bulk(source_site));
            }
          } else {
            const double neighbour_excess = convolution(site, x, y, z).real() / bulk;
            correlation_term = (6.0 * site_correlation_weight(site)) * neighbour_excess;
          }
          const double argument = -request.rism_reference_electrostatic_scale * (site_charge(site) * potential) *
                                      (site_charge(site) * potential) +
                                  correlation_term;
          const double bounded = argument < -50.0 ? -50.0 : (argument > 50.0 ? 50.0 : argument);
          const double ratio = hnc_closure
                                   ? Kokkos::exp(bounded)
                                   : (bounded < 0.0 ? Kokkos::exp(bounded) : 1.0 + bounded);
          const double target = bulk * (ratio > 0.0 ? ratio : 0.0);
          next(site, k) = (1.0 - mixing) * density(site, k) + mixing * target;
        });
    double iteration_residual = 0.0;
    Kokkos::parallel_reduce(
        "libsolvent::multisite_fft_residual", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, site_count * total),
        KOKKOS_LAMBDA(const std::size_t linear, double& value) {
          const std::size_t site = linear / total;
          const std::size_t k = linear % total;
          value = Kokkos::max(value, Kokkos::abs(next(site, k) - density(site, k)));
        },
        Kokkos::Max<double>(iteration_residual));
    residual = iteration_residual;
    std::swap(density, next);
    iterations = iter + 1;
    if (residual < request.convergence_threshold) break;
  }
  double energy = 0.0;
  Kokkos::parallel_reduce(
      "libsolvent::multisite_fft_energy", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, site_count * total),
      KOKKOS_LAMBDA(const std::size_t linear, double& value) {
        const std::size_t site = linear / total;
        const std::size_t k = linear % total;
        value += 0.5 * (density(site, k) - site_bulk(site)) * h * h * h;
      },
      energy);
  Kokkos::fence();
  auto host_density = Kokkos::create_mirror_view(density);
  Kokkos::deep_copy(host_density, density);
  std::vector<double> result_density(site_count * total);
  for (std::size_t site = 0; site < site_count; ++site) {
    for (std::size_t k = 0; k < total; ++k) result_density[site * total + k] = host_density(site, k);
  }
  return {energy, std::move(result_density), iterations, residual, residual < request.convergence_threshold};
}
#endif

GridSolve solve_grid_kokkos(const SolvationRequest& request) {
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const double h = std::max(request.grid_spacing, 1e-3);
  const double bulk = std::max(request.rism_bulk_density, 1e-12);
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const double correlation_length = std::max(request.rism_correlation_length, h);
  const double correlation_weight = std::exp(-(h*h) / (2.0*correlation_length*correlation_length)) / 6.0;
  const bool custom_kernel = has_rism_convolution_kernel(request.solvent);
  const bool hnc_closure = request.rism_closure == RismClosure::HNC;
  const std::size_t total = n*n*n;
  const double center = 0.5 * static_cast<double>(n-1) * h;
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
  // `distributed_fft` also selects the single-node FFT path.  Keeping the
  // stencil fallback available is useful on host-only Kokkos builds where a
  // six-neighbour update avoids FFT planning and complex work arrays.
  const bool use_fft = request.parallel.distributed_fft;
#else
  const bool use_fft = false;
#endif
  Kokkos::View<double*> density("rism_density", total), next("rism_density_next", total);
  Kokkos::deep_copy(density, bulk); Kokkos::deep_copy(next, bulk);
  const std::size_t nsource = electrostatic_source_count(request);
  Kokkos::View<double*> atom_x("atom_x", nsource);
  Kokkos::View<double*> atom_y("atom_y", nsource);
  Kokkos::View<double*> atom_z("atom_z", nsource);
  Kokkos::View<double*> atom_q("atom_q", nsource);
  auto hx = Kokkos::create_mirror_view(atom_x); auto hy = Kokkos::create_mirror_view(atom_y);
  auto hz = Kokkos::create_mirror_view(atom_z); auto hq = Kokkos::create_mirror_view(atom_q);
  std::size_t source_index = 0;
  for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
    hx(source_index) = position.x; hy(source_index) = position.y;
    hz(source_index) = position.z; hq(source_index) = charge; ++source_index;
  });
  Kokkos::deep_copy(atom_x, hx); Kokkos::deep_copy(atom_y, hy); Kokkos::deep_copy(atom_z, hz); Kokkos::deep_copy(atom_q, hq);
  Kokkos::View<double*> electrostatic_potential(
      "rism_electrostatic_potential", total);
  Kokkos::parallel_for(
      "libsolvent::rism_potential",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                          Kokkos::IndexType<std::size_t>>(0, total),
      KOKKOS_LAMBDA(const std::size_t k) {
        const std::size_t z = k / (n * n);
        const std::size_t y = (k / n) % n;
        const std::size_t x = k % n;
        const double px = static_cast<double>(x) * h - center;
        const double py = static_cast<double>(y) * h - center;
        const double pz = static_cast<double>(z) * h - center;
        double value = 0.0;
        for (std::size_t atom = 0; atom < atom_x.extent(0); ++atom) {
          const double dx = px - atom_x(atom), dy = py - atom_y(atom),
                       dz = pz - atom_z(atom);
          const double radius = Kokkos::sqrt(dx * dx + dy * dy + dz * dz +
                                             1.0e-16);
          value += atom_q(atom) / (radius > 0.5 * h ? radius : 0.5 * h);
        }
        electrostatic_potential(k) = value;
      });
  Kokkos::View<std::size_t*> kernel_x;
  Kokkos::View<std::size_t*> kernel_y;
  Kokkos::View<std::size_t*> kernel_z;
  Kokkos::View<double*> kernel_weights;
  if (custom_kernel && !use_fft) {
    std::vector<std::size_t> host_x;
    std::vector<std::size_t> host_y;
    std::vector<std::size_t> host_z;
    std::vector<double> host_weights;
    host_x.reserve(request.solvent.rism_convolution_kernel.size());
    host_y.reserve(request.solvent.rism_convolution_kernel.size());
    host_z.reserve(request.solvent.rism_convolution_kernel.size());
    host_weights.reserve(request.solvent.rism_convolution_kernel.size());
    for (std::size_t z = 0; z < n; ++z) {
      for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
          const double weight = request.solvent.rism_convolution_kernel[(z * n + y) * n + x];
          if (weight != 0.0) {
            host_x.push_back(x);
            host_y.push_back(y);
            host_z.push_back(z);
            host_weights.push_back(weight);
          }
        }
      }
    }
    kernel_x = Kokkos::View<std::size_t*>("rism_kernel_x", host_x.size());
    kernel_y = Kokkos::View<std::size_t*>("rism_kernel_y", host_y.size());
    kernel_z = Kokkos::View<std::size_t*>("rism_kernel_z", host_z.size());
    kernel_weights = Kokkos::View<double*>("rism_kernel_weights", host_weights.size());
    auto hx_kernel = Kokkos::create_mirror_view(kernel_x);
    auto hy_kernel = Kokkos::create_mirror_view(kernel_y);
    auto hz_kernel = Kokkos::create_mirror_view(kernel_z);
    auto hw_kernel = Kokkos::create_mirror_view(kernel_weights);
    for (std::size_t i = 0; i < host_weights.size(); ++i) {
      hx_kernel(i) = host_x[i];
      hy_kernel(i) = host_y[i];
      hz_kernel(i) = host_z[i];
      hw_kernel(i) = host_weights[i];
    }
    Kokkos::deep_copy(kernel_x, hx_kernel);
    Kokkos::deep_copy(kernel_y, hy_kernel);
    Kokkos::deep_copy(kernel_z, hz_kernel);
    Kokkos::deep_copy(kernel_weights, hw_kernel);
  }
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
  using Complex = Kokkos::complex<double>;
  using View3D = Kokkos::View<Complex***>;
  using Axes3D = KokkosFFT::axis_type<3>;
  Kokkos::DefaultExecutionSpace execution_space{};
  using Plan3D = KokkosFFT::Plan<decltype(execution_space), View3D, View3D, 3>;
  View3D field;
  View3D field_hat;
  View3D kernel;
  View3D kernel_hat;
  View3D convolution_hat;
  View3D convolution;
  std::unique_ptr<Plan3D> kernel_plan;
  std::unique_ptr<Plan3D> field_plan;
  std::unique_ptr<Plan3D> convolution_plan;
  if (use_fft) {
    field = View3D("rism_field", n, n, n);
    field_hat = View3D("rism_field_hat", n, n, n);
    kernel = View3D("rism_kernel", n, n, n);
    kernel_hat = View3D("rism_kernel_hat", n, n, n);
    convolution_hat = View3D("rism_convolution_hat", n, n, n);
    convolution = View3D("rism_convolution", n, n, n);
    const std::size_t kernel_tile = detail::rism_tile_edge<3>(request.parallel.tile_size);
    using KernelPolicy = Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::size_t>>;
    KernelPolicy kernel_policy({0, 0, 0}, {n, n, n}, {kernel_tile, kernel_tile, kernel_tile});
    if (custom_kernel) {
      auto host_kernel = Kokkos::create_mirror_view(kernel);
      for (std::size_t z = 0; z < n; ++z) {
        for (std::size_t y = 0; y < n; ++y) {
          for (std::size_t x = 0; x < n; ++x) {
            host_kernel(x, y, z) = Complex(
                request.solvent.rism_convolution_kernel[(z * n + y) * n + x], 0.0);
          }
        }
      }
      Kokkos::deep_copy(kernel, host_kernel);
    } else {
      Kokkos::parallel_for("libsolvent::rism_kernel_init", kernel_policy, KOKKOS_LAMBDA(const std::size_t x, const std::size_t y, const std::size_t z) {
        const bool x_neighbour = y == 0 && z == 0 && (x == 1 || x == n-1);
        const bool y_neighbour = x == 0 && z == 0 && (y == 1 || y == n-1);
        const bool z_neighbour = x == 0 && y == 0 && (z == 1 || z == n-1);
        const double weight = (x_neighbour || y_neighbour || z_neighbour) ? 1.0/6.0 : 0.0;
        kernel(x,y,z) = Complex(weight, 0.0);
      });
      double kernel_sum = 0.0;
      Kokkos::parallel_reduce("libsolvent::rism_kernel_sum", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, total), KOKKOS_LAMBDA(const std::size_t k, double& value) {
        const std::size_t z = k/(n*n), y = (k/n)%n, x = k%n;
        value += kernel(x,y,z).real();
      }, kernel_sum);
      Kokkos::parallel_for("libsolvent::rism_kernel_normalize", kernel_policy, KOKKOS_LAMBDA(const std::size_t x, const std::size_t y, const std::size_t z) {
        kernel(x,y,z) = Complex(kernel(x,y,z).real()/kernel_sum, 0.0);
      });
    }
    kernel_plan = std::make_unique<Plan3D>(
        execution_space, kernel, kernel_hat, KokkosFFT::Direction::forward,
        Axes3D{-3, -2, -1});
    field_plan = std::make_unique<Plan3D>(
        execution_space, field, field_hat, KokkosFFT::Direction::forward,
        Axes3D{-3, -2, -1});
    convolution_plan = std::make_unique<Plan3D>(
        execution_space, convolution_hat, convolution,
        KokkosFFT::Direction::backward, Axes3D{-3, -2, -1});
    kernel_plan->execute_impl(kernel, kernel_hat);
  }
#endif
  double residual = 0.0;
  std::size_t iterations = 0;
  const std::size_t tile = detail::rism_tile_edge<3>(request.parallel.tile_size);
  using GridPolicy = Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::size_t>>;
  GridPolicy grid_policy({0, 0, 0}, {n, n, n}, {tile, tile, tile});
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
    if (use_fft) {
      Kokkos::parallel_for("libsolvent::rism_field_pack", grid_policy, KOKKOS_LAMBDA(const std::size_t x, const std::size_t y, const std::size_t z) {
        const std::size_t k = (z*n + y)*n + x;
        field(x,y,z) = Complex(density(k)-bulk, 0.0);
      });
      field_plan->execute_impl(field, field_hat);
      Kokkos::parallel_for("libsolvent::rism_frequency_product", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, total), KOKKOS_LAMBDA(const std::size_t k) {
        const std::size_t z = k/(n*n), y = (k/n)%n, x = k%n;
        convolution_hat(x,y,z) = field_hat(x,y,z) * kernel_hat(x,y,z);
      });
      convolution_plan->execute_impl(convolution_hat, convolution);
    }
#endif
    Kokkos::parallel_for("libsolvent::rism_grid_update", grid_policy, KOKKOS_LAMBDA(const std::size_t x, const std::size_t y, const std::size_t z) {
      const std::size_t k = (z*n + y)*n + x;
      const double potential = electrostatic_potential(k);
      double neighbour_excess = 0.0;
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
      if (use_fft) {
        const double convolution_value = convolution(x,y,z).real();
        neighbour_excess = convolution_value / bulk;
      } else
#endif
      if (custom_kernel) {
        for (std::size_t term = 0; term < kernel_weights.extent(0); ++term) {
          const std::size_t sx = (x + n - kernel_x(term)) % n;
          const std::size_t sy = (y + n - kernel_y(term)) % n;
          const std::size_t sz = (z + n - kernel_z(term)) % n;
          neighbour_excess += kernel_weights(term) *
              (density(grid_index(sx, sy, sz, n)) - bulk) / bulk;
        }
      } else {
        neighbour_excess =
          (density(grid_index(periodic_neighbor(x,-1,n),y,z,n)) + density(grid_index(periodic_neighbor(x,1,n),y,z,n)) +
           density(grid_index(x,periodic_neighbor(y,-1,n),z,n)) + density(grid_index(x,periodic_neighbor(y,1,n),z,n)) +
           density(grid_index(x,y,periodic_neighbor(z,-1,n),n)) + density(grid_index(x,y,periodic_neighbor(z,1,n),n)) - 6.0*bulk) / bulk;
      }
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
      const double correlation_term = use_fft
          ? (custom_kernel ? neighbour_excess : (6.0 * correlation_weight) * neighbour_excess)
          : (custom_kernel ? neighbour_excess : correlation_weight * neighbour_excess);
#endif
      const double argument = -request.rism_reference_electrostatic_scale*potential*potential +
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
          correlation_term;
#else
          (custom_kernel ? neighbour_excess : correlation_weight * neighbour_excess);
#endif
      const double bounded = argument < -50.0 ? -50.0 : (argument > 50.0 ? 50.0 : argument);
      const double ratio = hnc_closure
          ? Kokkos::exp(bounded)
          : (bounded < 0.0 ? Kokkos::exp(bounded) : 1.0 + bounded);
      const double target = bulk * (ratio > 0.0 ? ratio : 0.0);
      next(k) = (1.0-mixing)*density(k) + mixing*target;
    });
    double iteration_residual = 0.0;
    Kokkos::parallel_reduce("libsolvent::rism_residual", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, total), KOKKOS_LAMBDA(const std::size_t k, double& value) {
      value = Kokkos::max(value, Kokkos::abs(next(k)-density(k)));
    }, Kokkos::Max<double>(iteration_residual));
    residual = iteration_residual;
    auto old = density; density = next; next = old;
    iterations = iter + 1;
    if (residual < request.convergence_threshold) break;
  }
  double energy = 0.0;
  Kokkos::parallel_reduce("libsolvent::rism_energy", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, total), KOKKOS_LAMBDA(const std::size_t k, double& value) {
    value += 0.5*(density(k)-bulk)*h*h*h;
  }, energy);
  Kokkos::fence();
  auto host_density = Kokkos::create_mirror_view(density); Kokkos::deep_copy(host_density, density);
  std::vector<double> result_density(total);
  for (std::size_t i = 0; i < total; ++i) result_density[i] = host_density(i);
  return {energy, std::move(result_density), iterations, residual, residual < request.convergence_threshold};
}
#endif

#ifdef LIBSOLVENT_HAS_KOKKOS
KOKKOS_INLINE_FUNCTION double kokkos_closure_derivative(double argument, int closure) {
  if (argument <= -50.0 || argument >= 50.0) return 0.0;
  if (closure == 1) return Kokkos::exp(argument);
  return argument < 0.0 ? Kokkos::exp(argument) : 1.0;
}

std::vector<Vec3> analytic_gradient_from_grid_kokkos(
    const SolvationRequest& request, const std::vector<double>& host_density,
    std::size_t site_count) {
  std::vector<Vec3> gradient(request.molecule.atoms.size());
  if (request.molecule.atoms.empty() || host_density.empty() ||
      !request.electrostatic_sources.empty() || request.rism_mixing <= 0.0) {
    return gradient;
  }
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const std::size_t total = n * n * n;
  if (host_density.size() < site_count * total) return gradient;
  const std::size_t atom_count = request.molecule.atoms.size();
  const std::size_t source_count = electrostatic_source_count(request);
  const double h = std::max(request.grid_spacing, 1e-3);
  const double center = 0.5 * static_cast<double>(n - 1) * h;
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const int closure = request.rism_closure == RismClosure::HNC ? 1 : 0;

  Kokkos::View<double**> density("rism_gradient_density", site_count, total);
  Kokkos::View<double**> slope("rism_gradient_slope", site_count, total);
  Kokkos::View<double*> potential("rism_gradient_potential", total);
  Kokkos::View<double**> lambda("rism_gradient_adjoint", site_count, total);
  Kokkos::View<double**> next_lambda("rism_gradient_adjoint_next", site_count, total);
  auto host_density_view = Kokkos::create_mirror_view(density);
  for (std::size_t site = 0; site < site_count; ++site) {
    for (std::size_t k = 0; k < total; ++k) {
      host_density_view(site, k) = host_density[site * total + k];
    }
  }
  Kokkos::deep_copy(density, host_density_view);
  Kokkos::deep_copy(lambda, 0.0);
  Kokkos::deep_copy(next_lambda, 0.0);

  Kokkos::View<double*> source_x("rism_gradient_source_x", source_count);
  Kokkos::View<double*> source_y("rism_gradient_source_y", source_count);
  Kokkos::View<double*> source_z("rism_gradient_source_z", source_count);
  Kokkos::View<double*> source_q("rism_gradient_source_q", source_count);
  auto host_x = Kokkos::create_mirror_view(source_x);
  auto host_y = Kokkos::create_mirror_view(source_y);
  auto host_z = Kokkos::create_mirror_view(source_z);
  auto host_q = Kokkos::create_mirror_view(source_q);
  std::size_t source_index = 0;
  for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
    host_x(source_index) = position.x;
    host_y(source_index) = position.y;
    host_z(source_index) = position.z;
    host_q(source_index) = charge;
    ++source_index;
  });
  Kokkos::deep_copy(source_x, host_x);
  Kokkos::deep_copy(source_y, host_y);
  Kokkos::deep_copy(source_z, host_z);
  Kokkos::deep_copy(source_q, host_q);

  Kokkos::View<double*> site_bulk("rism_gradient_bulk", site_count);
  Kokkos::View<double*> site_charge("rism_gradient_charge", site_count);
  Kokkos::View<double*> site_weight("rism_gradient_weight", site_count);
  auto host_bulk = Kokkos::create_mirror_view(site_bulk);
  auto host_charge = Kokkos::create_mirror_view(site_charge);
  auto host_weight = Kokkos::create_mirror_view(site_weight);
  for (std::size_t site = 0; site < site_count; ++site) {
    const bool multisite = !request.solvent.rism_sites.empty();
    const double bulk = multisite
        ? std::max(request.solvent.rism_sites[site].bulk_density, 1e-12)
        : std::max(request.rism_bulk_density, 1e-12);
    const double charge = multisite ? request.solvent.rism_sites[site].charge : 1.0;
    const double correlation_length = multisite
        ? std::max(request.solvent.rism_sites[site].correlation_length, h)
        : std::max(request.rism_correlation_length, h);
    host_bulk(site) = bulk;
    host_charge(site) = charge;
    host_weight(site) = std::exp(-(h * h) /
                                  (2.0 * correlation_length * correlation_length)) / 6.0;
  }
  Kokkos::deep_copy(site_bulk, host_bulk);
  Kokkos::deep_copy(site_charge, host_charge);
  Kokkos::deep_copy(site_weight, host_weight);

  Kokkos::parallel_for(
      "libsolvent::rism_gradient_potential",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                          Kokkos::IndexType<std::size_t>>(0, total),
      KOKKOS_LAMBDA(const std::size_t k) {
        const std::size_t z = k / (n * n);
        const std::size_t y = (k / n) % n;
        const std::size_t x = k % n;
        const double point_x = static_cast<double>(x) * h - center;
        const double point_y = static_cast<double>(y) * h - center;
        const double point_z = static_cast<double>(z) * h - center;
        double value = 0.0;
        for (std::size_t source = 0; source < source_x.extent(0); ++source) {
          const double dx = point_x - source_x(source);
          const double dy = point_y - source_y(source);
          const double dz = point_z - source_z(source);
          const double radius = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
          value += source_q(source) / (radius > 0.5 * h ? radius : 0.5 * h);
        }
        potential(k) = value;
      });

  // The linearized z/y/x index is used inside the kernel; a RangePolicy avoids
  // backend-specific MDRange tile restrictions for very small GPU grids.
  Kokkos::parallel_for(
      "libsolvent::rism_gradient_prepare", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, site_count * total),
      KOKKOS_LAMBDA(const std::size_t linear) {
        const std::size_t site = linear / total;
        const std::size_t k = linear % total;
        const std::size_t z = k / (n * n);
        const std::size_t y = (k / n) % n;
        const std::size_t x = k % n;
        const double bulk = site_bulk(site);
        const double charge = site_charge(site);
        const double value = potential(k);
        const double neighbour_excess =
            (density(site, grid_index(periodic_neighbor(x, -1, n), y, z, n)) +
             density(site, grid_index(periodic_neighbor(x, 1, n), y, z, n)) +
             density(site, grid_index(x, periodic_neighbor(y, -1, n), z, n)) +
             density(site, grid_index(x, periodic_neighbor(y, 1, n), z, n)) +
             density(site, grid_index(x, y, periodic_neighbor(z, -1, n), n)) +
             density(site, grid_index(x, y, periodic_neighbor(z, 1, n), n)) - 6.0 * bulk) / bulk;
        const double argument = -request.rism_reference_electrostatic_scale * (charge * value) * (charge * value) +
                                site_weight(site) * neighbour_excess;
        slope(site, k) = kokkos_closure_derivative(
            argument < -50.0 ? -50.0 : (argument > 50.0 ? 50.0 : argument), closure);
      });

  const double rhs = 0.5 * h * h * h;
  const std::size_t adjoint_limit = std::max<std::size_t>(request.max_iterations * 4, 200);
  for (std::size_t iteration = 0; iteration < adjoint_limit; ++iteration) {
    Kokkos::parallel_for(
        "libsolvent::rism_gradient_adjoint", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, site_count * total),
        KOKKOS_LAMBDA(const std::size_t linear) {
          const std::size_t site = linear / total;
          const std::size_t k = linear % total;
          const std::size_t z = k / (n * n);
          const std::size_t y = (k / n) % n;
          const std::size_t x = k % n;
          const std::size_t xm = grid_index(periodic_neighbor(x, -1, n), y, z, n);
          const std::size_t xp = grid_index(periodic_neighbor(x, 1, n), y, z, n);
          const std::size_t ym = grid_index(x, periodic_neighbor(y, -1, n), z, n);
          const std::size_t yp = grid_index(x, periodic_neighbor(y, 1, n), z, n);
          const std::size_t zm = grid_index(x, y, periodic_neighbor(z, -1, n), n);
          const std::size_t zp = grid_index(x, y, periodic_neighbor(z, 1, n), n);
          next_lambda(site, k) = rhs + (1.0 - mixing) * lambda(site, k) +
              mixing * site_weight(site) *
              (slope(site, xm) * lambda(site, xm) +
               slope(site, xp) * lambda(site, xp) +
               slope(site, ym) * lambda(site, ym) +
               slope(site, yp) * lambda(site, yp) +
               slope(site, zm) * lambda(site, zm) +
               slope(site, zp) * lambda(site, zp));
        });
    double change = 0.0;
    Kokkos::parallel_reduce(
        "libsolvent::rism_gradient_adjoint_residual",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, site_count * total),
        KOKKOS_LAMBDA(const std::size_t linear, double& value) {
          const std::size_t site = linear / total;
          const std::size_t k = linear % total;
          value = Kokkos::max(value, Kokkos::abs(next_lambda(site, k) - lambda(site, k)));
        },
        Kokkos::Max<double>(change));
    auto old = lambda;
    lambda = next_lambda;
    next_lambda = old;
    if (change < std::max(request.convergence_threshold * rhs, 1e-14)) break;
  }

  Kokkos::View<double*> gradient_device("rism_gradient_atoms", 3 * atom_count);
  Kokkos::deep_copy(gradient_device, 0.0);
  Kokkos::parallel_for(
      "libsolvent::rism_gradient_accumulate",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, site_count * atom_count * total),
      KOKKOS_LAMBDA(const std::size_t linear) {
        const std::size_t site_block = atom_count * total;
        const std::size_t site = linear / site_block;
        const std::size_t atom = (linear % site_block) / total;
        const std::size_t k = linear % total;
        const std::size_t z = k / (n * n);
        const std::size_t y = (k / n) % n;
        const std::size_t x = k % n;
        const double point_x = static_cast<double>(x) * h - center;
        const double point_y = static_cast<double>(y) * h - center;
        const double point_z = static_cast<double>(z) * h - center;
        const double dx = point_x - source_x(atom);
        const double dy = point_y - source_y(atom);
        const double dz = point_z - source_z(atom);
        const double radius = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
        if (radius <= 0.5 * h) return;
        const double inverse_cube = 1.0 / (radius * radius * radius);
        const double d_update = mixing * site_bulk(site) * slope(site, k) *
                                 (-(2.0 * request.rism_reference_electrostatic_scale) * site_charge(site) * site_charge(site) *
                                 potential(k));
        const double scale = lambda(site, k) * d_update * source_q(atom) * inverse_cube;
        Kokkos::atomic_add(&gradient_device(3 * atom), scale * dx);
        Kokkos::atomic_add(&gradient_device(3 * atom + 1), scale * dy);
        Kokkos::atomic_add(&gradient_device(3 * atom + 2), scale * dz);
      });
  Kokkos::fence();
  auto host_gradient = Kokkos::create_mirror_view(gradient_device);
  Kokkos::deep_copy(host_gradient, gradient_device);
  for (std::size_t atom = 0; atom < atom_count; ++atom) {
    gradient[atom] = {host_gradient(3 * atom), host_gradient(3 * atom + 1),
                      host_gradient(3 * atom + 2)};
  }
  return gradient;
}
#endif

double closure_derivative(double argument, RismClosure closure) {
  if (argument <= -50.0 || argument >= 50.0) return 0.0;
  if (closure == RismClosure::HNC) return std::exp(argument);
  return argument < 0.0 ? std::exp(argument) : 1.0;
}

// Differentiate the converged fixed point with an adjoint solve.  The
// current reference functional is E = 1/2 h^3 sum(rho-bulk), while the
// density update is rho'=(1-m)rho+m*bulk*closure(s).  Its Jacobian is a
// diagonal mixing term plus the six-neighbour stencil contribution.  Solving
// (I-J^T)lambda=dE/drho lets every atom gradient be accumulated from the
// already converged density, without displaced geometry solves.
std::vector<Vec3> analytic_gradient_from_grid(const SolvationRequest& request,
                                               const std::vector<double>& density,
                                               std::size_t site_count) {
  std::vector<Vec3> gradient(request.molecule.atoms.size());
  if (request.molecule.atoms.empty() || density.empty()) return gradient;
  if (!request.electrostatic_sources.empty()) return gradient;

  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const std::size_t total = n * n * n;
  if (density.size() < site_count * total) return gradient;
  const double h = std::max(request.grid_spacing, 1e-3);
  const double center = 0.5 * static_cast<double>(n - 1) * h;
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const auto index = [n](std::size_t x, std::size_t y, std::size_t z) {
    return (z * n + y) * n + x;
  };
  const auto neighbour = [n](std::size_t i, int delta) {
    if (n == 0) return std::size_t{0};
    if (delta == 0) return i % n;
    const std::size_t magnitude = delta < 0
        ? static_cast<std::size_t>(-(delta + 1)) + 1
        : static_cast<std::size_t>(delta);
    const std::size_t offset = magnitude % n;
    if (delta < 0)
      return offset <= i ? i - offset : n - (offset - i);
    return offset < n - i ? i + offset : offset - (n - i);
  };

  struct Source { Vec3 position; double charge; };
  std::vector<Source> sources;
  sources.reserve(electrostatic_source_count(request));
  for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
    sources.push_back({position, charge});
  });

  // Atom positions are the only movable electrostatic sources in the public
  // request.  Auxiliary electron-density quadrature points remain fixed; the
  // nuclear charge is still included in the potential and differentiated.
  std::vector<double> atom_source_charge(request.molecule.atoms.size(), 0.0);
  for (std::size_t atom = 0; atom < request.molecule.atoms.size(); ++atom) {
    atom_source_charge[atom] = request.electron_density.empty()
        ? request.molecule.atoms[atom].charge
        : static_cast<double>(request.molecule.atoms[atom].atomic_number);
  }

  std::vector<double> electrostatic_potential(total, 0.0);
  for (std::size_t z = 0; z < n; ++z)
    for (std::size_t y = 0; y < n; ++y)
      for (std::size_t x = 0; x < n; ++x) {
        const std::size_t k = index(x, y, z);
        const Vec3 p{static_cast<double>(x) * h - center,
                     static_cast<double>(y) * h - center,
                     static_cast<double>(z) * h - center};
        for (const auto &source : sources) {
          electrostatic_potential[k] +=
              source.charge / std::max(norm(p - source.position), 0.5 * h);
        }
      }

  for (std::size_t site = 0; site < site_count; ++site) {
    const bool multisite = !request.solvent.rism_sites.empty();
    const double bulk = multisite
        ? std::max(request.solvent.rism_sites[site].bulk_density, 1e-12)
        : std::max(request.rism_bulk_density, 1e-12);
    const double site_charge = multisite ? request.solvent.rism_sites[site].charge : 1.0;
    const double correlation_length = multisite
        ? std::max(request.solvent.rism_sites[site].correlation_length, h)
        : std::max(request.rism_correlation_length, h);
    const double correlation_weight =
        std::exp(-(h * h) / (2.0 * correlation_length * correlation_length)) / 6.0;
    const std::size_t offset = site * total;
    std::vector<double> closure_slope(total, 0.0);

    for (std::size_t z = 0; z < n; ++z) {
      for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
          const std::size_t k = index(x, y, z);
          const double value = electrostatic_potential[k];
          const double neighbour_excess =
              (density[offset + index(neighbour(x, -1), y, z)] +
               density[offset + index(neighbour(x, 1), y, z)] +
               density[offset + index(x, neighbour(y, -1), z)] +
               density[offset + index(x, neighbour(y, 1), z)] +
               density[offset + index(x, y, neighbour(z, -1))] +
               density[offset + index(x, y, neighbour(z, 1))] - 6.0 * bulk) / bulk;
          const double argument = -request.rism_reference_electrostatic_scale * (site_charge * value) * (site_charge * value) +
                                  correlation_weight * neighbour_excess;
          closure_slope[k] = closure_derivative(std::clamp(argument, -50.0, 50.0),
                                                request.rism_closure);
        }
      }
    }

    std::vector<double> lambda(total, 0.0), next_lambda(total, 0.0);
    const double rhs = 0.5 * h * h * h;
    // The same damping that stabilizes the primal fixed point makes this
    // stationary adjoint iteration robust for the supported reference grids.
    const std::size_t adjoint_limit = std::max<std::size_t>(request.max_iterations * 4, 200);
    for (std::size_t iteration = 0; iteration < adjoint_limit; ++iteration) {
      double change = 0.0;
      for (std::size_t z = 0; z < n; ++z) {
        for (std::size_t y = 0; y < n; ++y) {
          for (std::size_t x = 0; x < n; ++x) {
            const std::size_t k = index(x, y, z);
            const auto add_neighbour = [&](std::size_t nx, std::size_t ny, std::size_t nz) {
              return mixing * correlation_weight * closure_slope[index(nx, ny, nz)];
            };
            const double neighbour_sum =
                add_neighbour(neighbour(x, -1), y, z) * lambda[index(neighbour(x, -1), y, z)] +
                add_neighbour(neighbour(x, 1), y, z) * lambda[index(neighbour(x, 1), y, z)] +
                add_neighbour(x, neighbour(y, -1), z) * lambda[index(x, neighbour(y, -1), z)] +
                add_neighbour(x, neighbour(y, 1), z) * lambda[index(x, neighbour(y, 1), z)] +
                add_neighbour(x, y, neighbour(z, -1)) * lambda[index(x, y, neighbour(z, -1))] +
                add_neighbour(x, y, neighbour(z, 1)) * lambda[index(x, y, neighbour(z, 1))];
            next_lambda[k] = rhs + (1.0 - mixing) * lambda[k] + neighbour_sum;
            change = std::max(change, std::abs(next_lambda[k] - lambda[k]));
          }
        }
      }
      lambda.swap(next_lambda);
      if (change < std::max(request.convergence_threshold * rhs, 1e-14)) break;
    }

    for (std::size_t atom = 0; atom < request.molecule.atoms.size(); ++atom) {
      const double charge = atom_source_charge[atom];
      if (charge == 0.0) continue;
      Vec3 atom_gradient{};
      for (std::size_t z = 0; z < n; ++z) {
        for (std::size_t y = 0; y < n; ++y) {
          for (std::size_t x = 0; x < n; ++x) {
            const std::size_t k = index(x, y, z);
            const Vec3 p{static_cast<double>(x) * h - center,
                         static_cast<double>(y) * h - center,
                         static_cast<double>(z) * h - center};
            const Vec3 displacement = p - request.molecule.atoms[atom].position;
            const double raw_radius = norm(displacement);
            if (raw_radius <= 0.5 * h) continue;
            const double inverse_cube = 1.0 / (raw_radius * raw_radius * raw_radius);
            const Vec3 dpotential = displacement * (charge * inverse_cube);
            const double d_update = mixing * bulk * closure_slope[k] *
                                    (-(2.0 * request.rism_reference_electrostatic_scale) * site_charge * site_charge *
                                     electrostatic_potential[k]);
            atom_gradient += dpotential * (lambda[k] * d_update);
          }
        }
      }
      gradient[atom] += atom_gradient;
    }
  }
  return gradient;
}

} // namespace

void validate_rism_request(const SolvationRequest& request) {
  if (request.model != ModelKind::RISM3D)
    throw std::invalid_argument(
        "RISM validation requires request.model=RISM3D");
  switch (request.rism_closure) {
    case RismClosure::KH:
    case RismClosure::HNC:
      break;
    default:
      throw std::invalid_argument("invalid RISM closure");
  }
  switch (request.rism_long_range_treatment) {
    case RismLongRangeTreatment::Disabled:
    case RismLongRangeTreatment::NeutralSolvent:
    case RismLongRangeTreatment::IonicSolvent:
      break;
    default:
      throw std::invalid_argument("invalid RISM long-range treatment");
  }
  if (!std::isfinite(request.rism_reference_electrostatic_scale) ||
      request.rism_reference_electrostatic_scale < 0.0)
    throw std::invalid_argument(
        "rism_reference_electrostatic_scale must be finite and non-negative");
  validate_rism_iteration_options(request);
  validate_rism_grid_options(request);
  if (request.rism_equation != RismEquation::ReferenceFunctional &&
      request.rism_equation != RismEquation::OrnsteinZernike)
    throw std::invalid_argument("unknown RISM equation mode");
  const std::size_t site_count = request.solvent.rism_sites.size();
  const auto require_finite_kernel_values = [](const std::vector<double>& values,
                                               const char* name) {
    for (const double value : values) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must contain only finite values");
      }
    }
  };
  require_finite_kernel_values(request.solvent.rism_direct_correlation,
                               "rism_direct_correlation");
  require_finite_kernel_values(request.solvent.rism_convolution_kernel,
                               "rism_convolution_kernel");
  require_finite_kernel_values(request.solvent.rism_site_convolution_kernels,
                               "rism_site_convolution_kernels");
  require_finite_kernel_values(request.solvent.rism_bulk_susceptibility,
                               "rism_bulk_susceptibility");
  require_finite_kernel_values(request.solvent.rism_bulk_susceptibility_local,
                               "rism_bulk_susceptibility_local");
  const auto& radial = request.solvent.rism_radial_susceptibility;
  require_finite_kernel_values(radial.values, "rism_radial_susceptibility");
  const bool radial_supplied = !radial.values.empty() || radial.sample_count != 0 ||
                               radial.wave_number_spacing != 0.0;
  if (request.rism_equation == RismEquation::OrnsteinZernike) {
    const auto& solvent = request.solvent;
    const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
    const auto maximum = std::vector<double>().max_size();
    const bool local_supplied =
        !solvent.rism_bulk_susceptibility_local.empty() ||
        solvent.rism_bulk_susceptibility_local_z_begin != 0 ||
        solvent.rism_bulk_susceptibility_local_z_extent != 0;
    const bool distributed_requested =
        mpi_runtime_initialized() &&
        (request.parallel.backend == ParallelBackend::MPI ||
         request.parallel.backend == ParallelBackend::Auto);
    if (site_count == 0 || n > maximum/n || n*n > maximum/n ||
        site_count > maximum/site_count || site_count*site_count > maximum/(n*n*n) ||
        (!radial_supplied && !local_supplied &&
         solvent.rism_bulk_susceptibility.size() != site_count*site_count*n*n*n))
      throw std::invalid_argument("OZ requires explicit RISM sites and a complete bulk susceptibility");
    if (local_supplied) {
      if (radial_supplied || !distributed_requested)
        throw std::invalid_argument(
            "rank-local OZ susceptibility requires an active MPI backend");
      if (!solvent.rism_bulk_susceptibility.empty())
        throw std::invalid_argument(
            "OZ accepts one full or rank-local real-space susceptibility");
      if (solvent.rism_bulk_susceptibility_local_z_extent == 0 ||
          solvent.rism_bulk_susceptibility_local_z_begin >
              n - std::min(n, solvent.rism_bulk_susceptibility_local_z_extent) ||
          solvent.rism_bulk_susceptibility_local_z_extent > n)
        throw std::invalid_argument(
            "rank-local OZ susceptibility has an invalid z-slab range");
      const std::size_t plane = n * n;
      const std::size_t expected = site_count * site_count *
                                   solvent.rism_bulk_susceptibility_local_z_extent *
                                   plane;
      if (solvent.rism_bulk_susceptibility_local.size() != expected)
        throw std::invalid_argument(
            "rank-local OZ susceptibility has the wrong value count");
    }
    if (radial_supplied) {
      if (!solvent.rism_bulk_susceptibility.empty())
        throw std::invalid_argument("OZ accepts one of real-space or radial Fourier susceptibility");
      if (local_supplied)
        throw std::invalid_argument(
            "OZ accepts one radial or rank-local real-space susceptibility");
      if (radial.sample_count < 2 || !std::isfinite(radial.wave_number_spacing) ||
          radial.wave_number_spacing <= 0.0 ||
          radial.sample_count > maximum/(site_count*site_count) ||
          radial.values.size() != site_count*site_count*radial.sample_count)
        throw std::invalid_argument("OZ radial susceptibility requires S*S*K values, K>=2 and positive k spacing");
      const double last = static_cast<double>(radial.sample_count-1)*radial.wave_number_spacing;
      const double maximum_k = std::sqrt(3.0)*static_cast<double>(n/2)*
          (2.0*std::numbers::pi/static_cast<double>(n))/request.grid_spacing;
      if (!std::isfinite(last) || !std::isfinite(maximum_k) ||
          maximum_k > last*(1.0+64.0*std::numeric_limits<double>::epsilon()))
        throw std::invalid_argument("OZ radial susceptibility does not cover the Cartesian FFT wave numbers");
    }
    if (!solvent.rism_direct_correlation.empty() || !solvent.rism_convolution_kernel.empty() ||
        !solvent.rism_site_convolution_kernels.empty())
      throw std::invalid_argument("OZ susceptibility cannot be combined with reference-functional kernels");
    if (!std::isfinite(request.rism_minimum_distance) || request.rism_minimum_distance <= 0.0 ||
        !std::isfinite(request.rism_mixing) || request.rism_mixing <= 0.0 || request.rism_mixing > 1.0)
      throw std::invalid_argument("OZ requires a positive minimum distance and mixing in (0,1]");
    const double thermal = 8.617333262145e-5*solvent.temperature;
    if (!std::isfinite(thermal) || thermal <= 0.0)
      throw std::invalid_argument("OZ kBT must be positive and representable in eV");
    const std::size_t cells = n*n*n;
    // Density-weighted reciprocity makes the discretized OZ map self-adjoint
    // in the free-energy inner product, as required by its force expression.
    // A rank-local response can place the reversed periodic z plane on another
    // rank, so its cross-rank reciprocity must be checked by the producer or a
    // future collective validator rather than by this local request scan.
    if (!local_supplied)
      for (std::size_t target = 0; target < site_count; ++target)
        for (std::size_t source = 0; source < site_count; ++source)
          for (std::size_t k = 0; k < (radial_supplied ? radial.sample_count : cells); ++k) {
          const std::size_t x = k%n, y = (k/n)%n, z = k/(n*n);
          const std::size_t reversed = radial_supplied ? 0 : (((n-z)%n)*n+(n-y)%n)*n+(n-x)%n;
          const double left = solvent.rism_sites[target].bulk_density * (radial_supplied ?
              radial.values[(target*site_count+source)*radial.sample_count+k] :
              solvent.rism_bulk_susceptibility[(target*site_count+source)*cells+k]);
          const double right = solvent.rism_sites[source].bulk_density * (radial_supplied ?
              radial.values[(source*site_count+target)*radial.sample_count+k] :
              solvent.rism_bulk_susceptibility[(source*site_count+target)*cells+reversed]);
            if (!std::isfinite(left) || !std::isfinite(right) ||
                std::abs(left-right) > 1e-10*std::max({1.0e-14, std::abs(left), std::abs(right)}))
              throw std::invalid_argument("OZ susceptibility violates density-weighted reciprocity");
          }
  } else if (!request.solvent.rism_bulk_susceptibility.empty() ||
             !request.solvent.rism_bulk_susceptibility_local.empty() ||
             request.solvent.rism_bulk_susceptibility_local_z_begin != 0 ||
             request.solvent.rism_bulk_susceptibility_local_z_extent != 0 ||
             radial_supplied) {
    throw std::invalid_argument("bulk susceptibility requires rism_equation=OrnsteinZernike");
  }
  const bool site_count_square_overflows =
      site_count != 0 &&
      site_count > std::numeric_limits<std::size_t>::max() / site_count;
  if (!request.solvent.rism_direct_correlation.empty() &&
      (site_count < 2 || site_count_square_overflows ||
       request.solvent.rism_direct_correlation.size() != site_count * site_count)) {
    throw std::invalid_argument(
        "rism_direct_correlation must be empty or an N*N matrix for N RISM sites");
  }
  if (has_rism_convolution_kernel(request.solvent)) {
    if (site_count > 1) {
      throw std::invalid_argument(
          "rism_convolution_kernel currently supports one RISM site only");
    }
    const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
    if (n > std::numeric_limits<std::size_t>::max() / n ||
        n * n > std::numeric_limits<std::size_t>::max() / n ||
        request.solvent.rism_convolution_kernel.size() != n * n * n) {
      throw std::invalid_argument(
          "rism_convolution_kernel must contain exactly grid_points^3 values (minimum grid_points is 4)");
    }
  }
  if (has_rism_site_convolution_kernels(request.solvent)) {
    if (site_count < 2) {
      throw std::invalid_argument(
          "rism_site_convolution_kernels requires at least two RISM sites");
    }
    if (has_rism_direct_correlation(request.solvent)) {
      throw std::invalid_argument(
          "rism_site_convolution_kernels cannot be combined with rism_direct_correlation");
    }
    const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
    if (site_count > std::numeric_limits<std::size_t>::max() / site_count ||
        site_count * site_count > std::numeric_limits<std::size_t>::max() / n ||
        site_count * site_count * n > std::numeric_limits<std::size_t>::max() / n ||
        site_count * site_count * n * n > std::numeric_limits<std::size_t>::max() / n ||
        request.solvent.rism_site_convolution_kernels.size() !=
            site_count * site_count * n * n * n) {
      throw std::invalid_argument(
          "rism_site_convolution_kernels must contain site_count^2 * grid_points^3 values (minimum grid_points is 4)");
    }
  }
}

std::vector<Vec3> rism_analytic_gradient_from_density(
    const SolvationRequest& request, const std::vector<double>& density,
    std::size_t site_count) {
  if (request.rism_equation == RismEquation::OrnsteinZernike)
    return detail::oz_gradient_from_density(request, density, site_count);
  return analytic_gradient_from_grid(request, density, site_count);
}

std::vector<Vec3> rism_finite_difference_gradient(const SolvationRequest& request,
                                                   double step = 1e-4) {
  std::vector<Vec3> gradient(request.molecule.atoms.size());
  for (std::size_t atom = 0; atom < request.molecule.atoms.size(); ++atom) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      auto plus = request;
      auto minus = request;
      plus.derivatives = DerivativeLevel::Energy;
      minus.derivatives = DerivativeLevel::Energy;
      // Reaction-potential samples belong to the base geometry result.  The
      // displaced energy solves used by the numerical gradient only need the
      // scalar free energy; retaining the query list would repeat the full
      // grid sampling for every Cartesian coordinate and inflate Hessian/
      // gradient cost without changing the derivative.
      plus.reaction_potential_points.clear();
      minus.reaction_potential_points.clear();
      auto coordinate = [axis](Vec3& position) -> double& {
        return axis == 0 ? position.x : axis == 1 ? position.y : position.z;
      };
      const double original = coordinate(plus.molecule.atoms[atom].position);
      coordinate(plus.molecule.atoms[atom].position) += step;
      coordinate(minus.molecule.atoms[atom].position) -= step;
      const double positive = coordinate(plus.molecule.atoms[atom].position);
      const double negative = coordinate(minus.molecule.atoms[atom].position);
      if (!std::isfinite(original) || !std::isfinite(positive) ||
          !std::isfinite(negative) || positive <= original || negative >= original)
        throw std::invalid_argument(
            "RISM finite-difference displacement is not representable");
      const double value = (solve_rism3d(plus).energy - solve_rism3d(minus).energy) /
                           (2.0 * step);
      if (axis == 0) gradient[atom].x = value;
      else if (axis == 1) gradient[atom].y = value;
      else gradient[atom].z = value;
    }
  }
  return gradient;
}

std::vector<double> rism_finite_difference_hessian(const SolvationRequest& request,
                                                    double step = 2e-4) {
  const std::size_t degrees = request.molecule.atoms.size() * 3;
  std::vector<double> hessian(degrees * degrees, 0.0);
  const auto coordinate = [](Vec3& position, std::size_t axis) -> double& {
    return axis == 0 ? position.x : axis == 1 ? position.y : position.z;
  };
  const auto component = [](const Vec3& value, std::size_t axis) {
    return axis == 0 ? value.x : axis == 1 ? value.y : value.z;
  };
  for (std::size_t column = 0; column < degrees; ++column) {
    auto plus = request;
    auto minus = request;
    plus.derivatives = DerivativeLevel::Gradient;
    minus.derivatives = DerivativeLevel::Gradient;
    // The reaction potential is exported only for the unshifted geometry.
    // Avoid repeating its grid sampling in each displaced gradient solve.
    plus.reaction_potential_points.clear();
    minus.reaction_potential_points.clear();
    const std::size_t atom = column / 3;
    const std::size_t axis = column % 3;
    const double original = coordinate(plus.molecule.atoms[atom].position, axis);
    coordinate(plus.molecule.atoms[atom].position, axis) += step;
    coordinate(minus.molecule.atoms[atom].position, axis) -= step;
    const double positive = coordinate(plus.molecule.atoms[atom].position, axis);
    const double negative = coordinate(minus.molecule.atoms[atom].position, axis);
    if (!std::isfinite(original) || !std::isfinite(positive) ||
        !std::isfinite(negative) || positive <= original || negative >= original)
      throw std::invalid_argument(
          "RISM Hessian displacement is not representable");
    const auto plus_gradient = solve_rism3d(plus).gradient;
    const auto minus_gradient = solve_rism3d(minus).gradient;
    for (std::size_t row = 0; row < degrees; ++row) {
      hessian[row * degrees + column] =
          (component(plus_gradient[row / 3], row % 3) -
           component(minus_gradient[row / 3], row % 3)) / (2.0 * step);
    }
  }
  detail::symmetrize_hessian(hessian, degrees);
  return hessian;
}

static SolvationResult solve_rism3d_impl(const SolvationRequest& request,
                                        ParallelBackend effective_backend) {
  const bool distributed = request.parallel.backend == ParallelBackend::MPI ||
      (request.parallel.backend == ParallelBackend::Auto && mpi_runtime_initialized());
  if (distributed && mpi_runtime_initialized())
    detail::agree_solvation_operation(request, 5);
  detail::SolvationOperationScope operation_scope(
      distributed && mpi_runtime_initialized());
  // Enter collective physical/input agreement before rank-local validation,
  // just as the unified solve() entry point does for a distributed request.
  if (distributed) return solve_rism3d_mpi(request);
  validate_request(request);
  validate_parallel_backend(request.parallel);
  validate_rism_request(request);
  if (request.rism_equation == RismEquation::OrnsteinZernike)
    return solve_rism3d_oz(request);
  GridSolve grid;
  if (request.solvent.rism_sites.size() > 1) {
    if (has_rism_site_convolution_kernels(request.solvent)) {
#ifdef LIBSOLVENT_HAS_KOKKOS
#if defined(LIBSOLVENT_HAS_KOKKOS_FFT)
      if (use_kokkos(request.parallel) && request.parallel.distributed_fft) {
        grid = solve_grid_multisite_kokkos_fft(request);
      } else if (use_kokkos(request.parallel) &&
                 effective_backend == ParallelBackend::Kokkos) {
        throw std::invalid_argument(
            "explicit Kokkos multisite pair kernels require distributed_fft=true");
      } else {
        // The non-FFT multisite kernel is the portable reference path when a
        // caller explicitly disables FFTs on a host build.
        grid = solve_grid_multisite_serial(request);
      }
#else
      grid = use_kokkos(request.parallel) ? solve_grid_multisite_kokkos(request)
                                          : solve_grid_multisite_serial(request);
#endif
#else
      grid = solve_grid_multisite_serial(request);
#endif
    } else {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (use_kokkos(request.parallel)) {
#if defined(LIBSOLVENT_HAS_KOKKOS_FFT)
      if (request.parallel.distributed_fft) {
      grid = solve_grid_multisite_kokkos_fft(request);
      } else {
        grid = solve_grid_multisite_kokkos(request);
      }
#else
      grid = solve_grid_multisite_kokkos(request);
#endif
    } else {
      grid = solve_grid_multisite_serial(request);
    }
#else
    grid = solve_grid_multisite_serial(request);
#endif
    }
  } else {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (has_rism_convolution_kernel(request.solvent)) {
#if defined(LIBSOLVENT_HAS_KOKKOS_FFT)
      grid = use_kokkos(request.parallel) ? solve_grid_kokkos(request) : solve_grid_serial(request);
#else
      grid = use_kokkos(request.parallel) ? solve_grid_kokkos(request)
                                          : solve_grid_serial(request);
#endif
    } else {
      grid = use_kokkos(request.parallel) ? solve_grid_kokkos(request) : solve_grid_serial(request);
    }
#else
    grid = solve_grid_serial(request);
#endif
  }
  SolvationResult result;
  result.energy = grid.energy;
  result.solvent_density = std::move(grid.density);
  result.iterations = grid.iterations;
  result.residual = grid.residual;
  result.converged = grid.converged;
  // The reference grid is retained in full on the calling rank.  Populate
  // the same layout metadata as the distributed OZ backends so consumers can
  // interpret density without special-casing the legacy reference solver.
  result.global_grid_points = std::max<std::size_t>(request.grid_points, 4);
  result.grid_z_begin = 0;
  result.grid_z_extent = result.global_grid_points;
  result.grid_center = request.rism_grid_center;
  result.distributed = false;
  result.density_site_count = std::max<std::size_t>(request.solvent.rism_sites.size(), 1);
  if (request.derivatives != DerivativeLevel::Energy) {
    if (has_rism_direct_correlation(request.solvent) ||
        has_rism_convolution_kernel(request.solvent) ||
        has_rism_site_convolution_kernels(request.solvent)) {
      result.gradient = rism_finite_difference_gradient(request);
    } else {
#ifdef LIBSOLVENT_HAS_KOKKOS
      result.gradient = use_kokkos(request.parallel)
          ? analytic_gradient_from_grid_kokkos(request, result.solvent_density,
                                               result.density_site_count)
          : rism_analytic_gradient_from_density(request, result.solvent_density,
                                                result.density_site_count);
#else
      result.gradient = rism_analytic_gradient_from_density(request, result.solvent_density,
                                                            result.density_site_count);
#endif
    }
  }
  if (request.derivatives == DerivativeLevel::Hessian) {
    result.hessian = rism_finite_difference_hessian(request);
    result.hessian_source = HessianSource::CentralDifferenceReference;
  }
  return result;
}
SolvationResult solve_rism3d(const SolvationRequest& request) {
  return solve_rism3d_impl(request, request.parallel.backend);
}

SolvationResult detail::solve_local_kokkos_rism(const SolvationRequest& request) {
  return solve_rism3d_impl(request, ParallelBackend::Kokkos);
}
} // namespace libsolvent
