#include "SolventKernals/OzPair.hpp"
#include <cmath>
#include <stdexcept>
#ifndef LIBSOLVENT_CUDA_RISM_ONLY
#include <KokkosFFT.hpp>
#include <Kokkos_Core.hpp>
#endif

namespace libsolvent {
double oz_pair_kh(double temperature, double gamma, double bare_energy) {
  const double kt = 8.617333262145e-5 * temperature;
  if (!(kt > 0. && std::isfinite(kt)))
    throw std::invalid_argument("Expected positive finite thermal energy");
  const double x = -bare_energy / kt, y = x + gamma;
  if (!std::isfinite(x) || !std::isfinite(y))
    throw std::invalid_argument(
        "Expected finite pair inputs and positive temperature");
  // log g_KH(y) - log g_KH(x). Avoid subtracting large repulsions or
  // two nearly equal logarithms when the solvent response is weak.
  double difference;
  if (x <= 0. && y <= 0.)
    difference = gamma;
  else if (x >= 0. && y >= 0.)
    difference = gamma >= 0. ? std::log1p(gamma / (1 + x))
                             : -std::log1p(-gamma / (1 + y));
  else
    difference = x > 0. ? y - std::log1p(x) : std::log1p(y) - x;
  const double energy = -kt * difference;
  if (!std::isfinite(energy))
    throw std::overflow_error("Nonfinite KH pair work");
  return energy;
}

#ifdef LIBSOLVENT_CUDA_RISM_ONLY
SolvationResult oz_pair_fields(const SolvationRequest &, const std::vector<double> &,
                               const std::vector<std::size_t> &) {
  throw std::runtime_error("OZ pair fields unavailable in the CUDA RISM-only build");
}

std::vector<double> oz_pair_indirect(const AmberXvvData &,
                                     const SolvationResult &,
                                     const SolvationResult &, double) {
  throw std::runtime_error(
      "OZ pair maps unavailable in the CUDA RISM-only build");
}
#else
namespace {
void check(const SolvationResult &r, std::size_t n, std::size_t sites) {
  const auto size = r.rism_direct_correlation.size();
  if (n < 4 || !sites || !r.converged || r.distributed ||
      !std::isfinite(r.residual) || r.residual < 0. ||
      r.global_grid_points != n || r.grid_z_begin || r.grid_z_extent != n ||
      r.density_site_count != sites ||
      r.rism_total_correlation.size() != size ||
      n > size / sites / n / n || size != sites * n * n * n)
    throw std::invalid_argument(
        "Expected matching converged full OZ monomer fields");
}
} // namespace

std::vector<double> oz_pair_indirect(const AmberXvvData &bulk,
                                     const SolvationResult &a,
                                     const SolvationResult &b, double dx) {
  const auto n = a.global_grid_points, sites = bulk.sites.size();
  check(a, n, sites);
  check(b, n, sites);
  const double dv = dx * dx * dx;
  if (!(dv > 0. && std::isfinite(dv)))
    throw std::invalid_argument("Expected a positive finite cell volume");
  if (!Kokkos::is_initialized() || Kokkos::is_finalized())
    throw std::runtime_error("OZ pair maps require an active Kokkos runtime");
  using Exec = Kokkos::DefaultExecutionSpace;
  using Real = Kokkos::View<double ***, Kokkos::LayoutRight>;
  using Spectrum =
      Kokkos::View<Kokkos::complex<double> ***, Kokkos::LayoutRight>;
  using Host =
      Kokkos::View<const double ***, Kokkos::LayoutRight, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
  Exec exec;
  const auto cells = n * n * n, nx = n / 2 + 1;
  Real tmp("oz_pair_grid", n, n, n);
  Spectrum ca("oz_pair_c", n, n, nx), hb("oz_pair_h", n, n, nx),
      sum("oz_pair_sum", n, n, nx);
  const KokkosFFT::axis_type<3> axes{-3, -2, -1};
  KokkosFFT::Plan<Exec, Real, Spectrum, 3> forward(
      exec, tmp, ca, KokkosFFT::Direction::forward, axes);
  KokkosFFT::Plan<Exec, Spectrum, Real, 3> inverse(
      exec, sum, tmp, KokkosFFT::Direction::backward, axes);
  // Stream sites through a single plan pair. Workspace is independent of
  // the number of sites. rho_s already includes the site multiplicity.
  for (std::size_t s = 0; s < sites; ++s) {
    const double w = dv * bulk.sites[s].bulk_density;
    if (!(w > 0. && std::isfinite(w)))
      throw std::invalid_argument("Expected finite positive site densities");
    Kokkos::deep_copy(
        exec, tmp, Host(a.rism_direct_correlation.data() + s * cells, n, n, n));
    KokkosFFT::execute(forward, tmp, ca);
    Kokkos::deep_copy(
        exec, tmp, Host(b.rism_total_correlation.data() + s * cells, n, n, n));
    KokkosFFT::execute(forward, tmp, hb);
    Kokkos::parallel_for(
        "oz_pair_spectrum", Range(exec, 0, n * n * nx),
        KOKKOS_LAMBDA(std::size_t i) {
          sum.data()[i] += w * ca.data()[i] * Kokkos::conj(hb.data()[i]);
        });
  }
  KokkosFFT::execute(inverse, sum, tmp);
  exec.fence();
  auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tmp);
  std::vector<double> data(host.data(), host.data() + cells);
  for (double value : data)
    if (!std::isfinite(value))
      throw std::overflow_error("Nonfinite OZ pair map");
  return data;
}
#endif
} // namespace libsolvent
