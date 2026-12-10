#pragma once

#include "libsolvent/rism.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>
#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace libsolvent::detail {

#ifdef LIBSOLVENT_HAS_KOKKOS
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
double oz_long_range_exp(double value) {
#ifdef LIBSOLVENT_HAS_KOKKOS
  return Kokkos::exp(value);
#else
  return std::exp(value);
#endif
}

#ifdef LIBSOLVENT_HAS_KOKKOS
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
double oz_long_range_erfc(double value) {
#ifdef LIBSOLVENT_HAS_KOKKOS
  return Kokkos::erfc(value);
#else
  return std::erfc(value);
#endif
}

// erfcx(x)=exp(x*x)*erfc(x), for x>=0. The asymptotic recurrence is
// DLMF 7.12.1 (https://dlmf.nist.gov/7.12.E1); on the positive real axis
// its error is bounded by the first omitted term. At x>=20, 16 terms
// are sufficient for double precision without an overflowing exponential.
#ifdef LIBSOLVENT_HAS_KOKKOS
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
double oz_long_range_erfcx_nonnegative(double x) {
  if (x < 20.0)
    return oz_long_range_exp(x * x) * oz_long_range_erfc(x);
  constexpr double inverse_sqrt_pi = 0.564189583547756286948079451561;
  const double inverse = 1.0 / x;
  const double square = inverse * inverse;
  double sum = 1.0, term = 1.0;
  for (int m = 1; m < 16; ++m) {
    term *= -(static_cast<double>(m) - 0.5) * square;
    sum += term;
    if ((term < 0.0 ? -term : term) <=
        std::numeric_limits<double>::epsilon() * sum)
      break;
  }
  return inverse_sqrt_pi * inverse * sum;
}

// The Gaussian-screened Yukawa bracket, rewritten without exp(a*a)*0:
// exp(a*a)[exp(-kappa*r)erfc(a-b)-exp(kappa*r)erfc(a+b)],
// a=kappa*eta/2, b=r/eta. For a>=b this equals
// exp(-b*b)[erfcx(a-b)-erfcx(a+b)]. A large kappa*r alone does not
// justify dropping the tail when eta is large.
#ifdef LIBSOLVENT_HAS_KOKKOS
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
double oz_screened_tail_bracket(double radius, double eta, double kappa) {
  if (radius == std::numeric_limits<double>::infinity())
    return 0.0;
  const double a = (0.5 * kappa) * eta, b = radius / eta;
  if (kappa == 0.0) {
#ifdef LIBSOLVENT_HAS_KOKKOS
    return 2.0 * Kokkos::erf(b);
#else
    return 2.0 * std::erf(b);
#endif
  }
  const double first = a - b, second = a + b;
  if (first < 0.0) {
    // Here the first exponential has a nonpositive exponent. Form it from
    // kappa*r to avoid overflowing a*a or the intermediate 2*b.
    const double exponent = -(kappa * radius) * (1.0 - 0.5 * (a / b));
    return oz_long_range_exp(exponent) * oz_long_range_erfc(first) -
           oz_long_range_exp(-b * b) *
               oz_long_range_erfcx_nonnegative(second);
  }
  constexpr double inverse_sqrt_pi = 0.564189583547756286948079451561;
  double difference = 0.0;
  if (first >= 20.0) {
    // Subtract inverse odd powers algebraically, retaining a tiny difference
    // even when a-b and a+b round to the same double for a broad Gaussian.
    const double inverse_first = 1.0 / first;
    const double inverse_second = 1.0 / second;
    const double square_first = inverse_first * inverse_first;
    const double square_second = inverse_second * inverse_second;
    const double delta = (b / second) * (2.0 / first);
    const double square_delta = delta * (inverse_first + inverse_second);
    double power_difference = delta, second_power = inverse_second;
    double coefficient = 1.0, sum = delta;
    for (int m = 1; m < 16; ++m) {
      power_difference = power_difference * square_first +
                         second_power * square_delta;
      second_power *= square_second;
      coefficient *= -(static_cast<double>(m) - 0.5);
      const double term = coefficient * power_difference;
      sum += term;
      if ((term < 0.0 ? -term : term) <=
          std::numeric_limits<double>::epsilon() * sum)
        break;
    }
    difference = inverse_sqrt_pi * sum;
  } else if (b < 1e-8 * (1.0 + a)) {
    // The central difference has O(b*b) relative truncation error here.
    difference = 4.0 * b *
                 (inverse_sqrt_pi -
                  a * oz_long_range_erfcx_nonnegative(a));
  } else {
    difference = oz_long_range_erfcx_nonnegative(first) -
                 oz_long_range_erfcx_nonnegative(second);
  }
  return oz_long_range_exp(-b * b) * difference;
}

struct OzLongRangeFields {
  std::vector<double> direct;
  std::vector<double> total;
};

// Uniform real-space representation of Amber's k=0 TCF correction. The
// returned values are added to h at every grid cell, after the OZ response
// convolution and before the closure residual/free-energy evaluation.
std::vector<double> make_oz_xvv_k0_correction(
    const SolvationRequest &request, std::size_t grid_points);

// d(huvk0_site)/dQ for Q in positive elementary-charge units. This remains
// defined at Q=0; dividing the current huvk0 by Q would lose that derivative.
std::vector<double> make_oz_xvv_k0_charge_derivative(
    const SolvationRequest &request, std::size_t grid_points);

// Host-side parameters shared by the CPU and FFT implementations. The
// reciprocal-space path samples the same Gaussian-smeared asymptotic field as
// the serial reference, with the grid origin retained explicitly so a shifted
// fixed OZ box has the correct Fourier phase.
struct OzLongRangeMetadata {
  bool enabled{false};
  bool ionic{false};
  std::size_t grid_points{0};
  double beta{0.0};
  double eta{0.0};
  double kappa{0.0};
  double dielectric{1.0};
  double volume{0.0};
  double minimum_distance{0.0};
  Vec3 grid_offset{};
  std::vector<Vec3> sources;
  std::vector<double> charges;
};

bool oz_long_range_enabled(const SolvationRequest &request);
OzLongRangeMetadata make_oz_long_range_metadata(const SolvationRequest &request,
                                                 std::size_t grid_points);
bool oz_long_range_reciprocal_allowed(const OzLongRangeMetadata &metadata);

#ifdef LIBSOLVENT_HAS_KOKKOS
using OzLongRangeSourceTable = Kokkos::View<double **>;
using OzLongRangeSiteCharges = Kokkos::View<double *>;

template <class Spectrum>
void fill_oz_long_range_spectrum(
    const OzLongRangeSourceTable &sources,
    const OzLongRangeSiteCharges &site_charges, const Spectrum &spectrum,
    const OzLongRangeMetadata &metadata, double spacing, bool screened,
    Kokkos::DefaultExecutionSpace execution = {}) {
  using Exec = Kokkos::DefaultExecutionSpace;
  using Complex = Kokkos::complex<double>;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
  const std::size_t n = metadata.grid_points;
  const std::size_t nx = n / 2 + 1, cells = n * n * nx;
  const std::size_t sites = site_charges.extent(0);
  const std::size_t source_count = sources.extent(0);
  const double volume = metadata.volume, beta = metadata.beta,
               eta = metadata.eta, kappa = metadata.kappa,
               dielectric = metadata.dielectric;
  const Vec3 offset = metadata.grid_offset;
  constexpr double pi = 3.141592653589793238462643383279502884;
  const auto source_view = sources;
  const auto charges = site_charges;
  Kokkos::parallel_for(
      "oz_long_range_spectrum", Policy(execution, 0, sites * cells),
      KOKKOS_LAMBDA(std::size_t index) {
        const std::size_t site = index / cells, k = index % cells;
        const std::size_t z = k / (n * nx), y = (k / nx) % n, x = k % nx;
        const long long mx = x <= n / 2
                                 ? static_cast<long long>(x)
                                 : static_cast<long long>(x) -
                                       static_cast<long long>(n);
        const long long my = y <= n / 2
                                 ? static_cast<long long>(y)
                                 : static_cast<long long>(y) -
                                       static_cast<long long>(n);
        const long long mz = z <= n / 2
                                 ? static_cast<long long>(z)
                                 : static_cast<long long>(z) -
                                       static_cast<long long>(n);
        const double kx = 2.0 * pi * static_cast<double>(mx) /
                          (static_cast<double>(n) * spacing);
        const double ky = 2.0 * pi * static_cast<double>(my) /
                          (static_cast<double>(n) * spacing);
        const double kz = 2.0 * pi * static_cast<double>(mz) /
                          (static_cast<double>(n) * spacing);
        const double k2 = kx * kx + ky * ky + kz * kz;
        Complex source_sum(0.0, 0.0);
        const bool even = n % 2 == 0;
        const bool ax = even && x == n/2, ay = even && y == n/2,
                   az = even && z == n/2;
        for (std::size_t source = 0; source < source_count; ++source) {
          const double px = kx * (source_view(source, 0) - offset.x);
          const double py = ky * (source_view(source, 1) - offset.y);
          const double pz = kz * (source_view(source, 2) - offset.z);
          // A continuous, off-grid source need not be Hermitian where the
          // discrete grid aliases +Nyquist and -Nyquist. The old C2C map
          // took Re(IFFT(F)); its real FFT equivalent uses
          // (F(k) + conj(F(-k))) / 2. Aliased axes retain their sign in
          // BOTH frequencies, hence cos(sum of their phases), not a product.
          const double aliased = (ax ? px : 0.0) + (ay ? py : 0.0)
                               + (az ? pz : 0.0);
          const double phase = -((ax ? 0.0 : px) + (ay ? 0.0 : py)
                               + (az ? 0.0 : pz));
          const double weight = source_view(source, 3) *
              (ax || ay || az ? Kokkos::cos(aliased) : 1.0);
          source_sum += Complex(weight * Kokkos::cos(phase),
                                weight * Kokkos::sin(phase));
        }
        // Keep the zero-frequency Gaussian exactly one even when eta*eta
        // would overflow. Nonzero modes may safely underflow to zero.
        const double scaled_wave = (0.5 * eta) * Kokkos::sqrt(k2);
        const double gaussian = Kokkos::exp(-scaled_wave * scaled_wave);
        const double denominator =
            screened ? dielectric * (k2 + kappa * kappa) : k2;
        const double coefficient =
            denominator == 0.0
                ? 0.0
                : -beta * 14.3996454784255 * 4.0 * pi * charges(site) *
                      gaussian / (denominator * volume);
        spectrum(site, z, y, x) = source_sum * coefficient;
      });
}

template <class Spectrum>
void fill_oz_long_range_spectrum_xslab(
    const OzLongRangeSourceTable &sources,
    const OzLongRangeSiteCharges &site_charges, const Spectrum &spectrum,
    const OzLongRangeMetadata &metadata, double spacing, std::size_t x_start,
    bool screened, Kokkos::DefaultExecutionSpace execution = {}) {
  using Exec = Kokkos::DefaultExecutionSpace;
  using Complex = Kokkos::complex<double>;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
  const std::size_t n = metadata.grid_points;
  const std::size_t local_x = spectrum.extent(0);
  const std::size_t sites = site_charges.extent(0);
  const std::size_t source_count = sources.extent(0);
  const double volume = metadata.volume, beta = metadata.beta,
               eta = metadata.eta, kappa = metadata.kappa,
               dielectric = metadata.dielectric;
  const Vec3 offset = metadata.grid_offset;
  constexpr double pi = 3.141592653589793238462643383279502884;
  const auto source_view = sources;
  const auto charges = site_charges;
  Kokkos::parallel_for(
      "oz_long_range_xslab_spectrum",
      Policy(execution, 0, local_x * n * n * sites),
      KOKKOS_LAMBDA(std::size_t index) {
        const std::size_t site = index % sites;
        const std::size_t k = index / sites;
        const std::size_t x = k / (n * n), y = (k / n) % n, z = k % n;
        const std::size_t global_x = x_start + x;
        const long long mx = global_x <= n / 2
                                 ? static_cast<long long>(global_x)
                                 : static_cast<long long>(global_x) -
                                       static_cast<long long>(n);
        const long long my = y <= n / 2
                                 ? static_cast<long long>(y)
                                 : static_cast<long long>(y) -
                                       static_cast<long long>(n);
        const long long mz = z <= n / 2
                                 ? static_cast<long long>(z)
                                 : static_cast<long long>(z) -
                                       static_cast<long long>(n);
        const double kx = 2.0 * pi * static_cast<double>(mx) /
                          (static_cast<double>(n) * spacing);
        const double ky = 2.0 * pi * static_cast<double>(my) /
                          (static_cast<double>(n) * spacing);
        const double kz = 2.0 * pi * static_cast<double>(mz) /
                          (static_cast<double>(n) * spacing);
        const double k2 = kx * kx + ky * ky + kz * kz;
        Complex source_sum(0.0, 0.0);
        for (std::size_t source = 0; source < source_count; ++source) {
          const double phase =
              kx * (source_view(source, 0) - offset.x) +
              ky * (source_view(source, 1) - offset.y) +
              kz * (source_view(source, 2) - offset.z);
          source_sum += Complex(source_view(source, 3) * Kokkos::cos(-phase),
                                source_view(source, 3) * Kokkos::sin(-phase));
        }
        const double scaled_wave = (0.5 * eta) * Kokkos::sqrt(k2);
        const double gaussian = Kokkos::exp(-scaled_wave * scaled_wave);
        const double denominator =
            screened ? dielectric * (k2 + kappa * kappa) : k2;
        const double coefficient =
            denominator == 0.0
                ? 0.0
                : -beta * 14.3996454784255 * 4.0 * pi * charges(site) *
                      gaussian / (denominator * volume);
        spectrum(x, y, z, site) = source_sum * coefficient;
      });
}

template <class DirectField, class TotalField>
void fill_oz_long_range_real_fields(
    const OzLongRangeSourceTable &sources,
    const OzLongRangeSiteCharges &site_charges, const DirectField &direct,
    const TotalField &total, const OzLongRangeMetadata &metadata,
    double spacing, Kokkos::DefaultExecutionSpace execution = {}) {
  using Exec = Kokkos::DefaultExecutionSpace;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
  const std::size_t n = metadata.grid_points;
  const std::size_t cells = n * n * n;
  const std::size_t sites = site_charges.extent(0);
  const std::size_t source_count = sources.extent(0);
  const double beta = metadata.beta, eta = metadata.eta,
               kappa = metadata.kappa, dielectric = metadata.dielectric,
               floor = metadata.minimum_distance;
  const Vec3 offset = metadata.grid_offset;
  // The screened h tail is only needed by reciprocal-space ionic OZ, where
  // the periodic response is corrected before inverse FFT.  Non-neutral
  // real-space fallback callers pass an empty `total` view because that path
  // applies the complete c field directly.
  const bool ionic = metadata.ionic && total.extent(0) != 0;
  const auto source_view = sources;
  const auto charges = site_charges;
  Kokkos::parallel_for(
      "oz_long_range_real_fields", Policy(execution, 0, sites * cells),
      KOKKOS_LAMBDA(std::size_t index) {
        const std::size_t site = index / cells, k = index % cells;
        const std::size_t x = k % n, y = (k / n) % n, z = k / (n * n);
        const double px = offset.x + static_cast<double>(x) * spacing;
        const double py = offset.y + static_cast<double>(y) * spacing;
        const double pz = offset.z + static_cast<double>(z) * spacing;
        double direct_value = 0.0, total_value = 0.0;
        for (std::size_t source = 0; source < source_count; ++source) {
          const double dx = px - source_view(source, 0);
          const double dy = py - source_view(source, 1);
          const double dz = pz - source_view(source, 2);
          const double radius = Kokkos::fmax(
              floor, Kokkos::hypot(Kokkos::hypot(dx, dy), dz));
          const double charge = source_view(source, 3);
          direct_value += -beta * 14.3996454784255 * charges(site) * charge /
                          radius * Kokkos::erf(radius / eta);
          if (ionic) {
            const double bracket =
                oz_screened_tail_bracket(radius, eta, kappa);
            total_value +=
                -beta * 14.3996454784255 * charges(site) * charge /
                (2.0 * dielectric * radius) * bracket;
          }
        }
        direct(index) = direct_value;
        if (ionic)
          total(index) = total_value;
      });
}

template <class DirectField, class TotalField>
void fill_oz_long_range_real_fields_zslab(
    const OzLongRangeSourceTable &sources,
    const OzLongRangeSiteCharges &site_charges, const DirectField &direct,
    const TotalField &total, const OzLongRangeMetadata &metadata,
    double spacing, std::size_t z_start, std::size_t local_cells,
    Kokkos::DefaultExecutionSpace execution = {}) {
  using Exec = Kokkos::DefaultExecutionSpace;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
  const std::size_t n = metadata.grid_points;
  const std::size_t sites = site_charges.extent(0);
  const std::size_t source_count = sources.extent(0);
  const double beta = metadata.beta, eta = metadata.eta,
               kappa = metadata.kappa, dielectric = metadata.dielectric,
               floor = metadata.minimum_distance;
  const Vec3 offset = metadata.grid_offset;
  // See the full-grid helper above: avoid evaluating h^(lr) when the caller
  // selected the non-neutral real-space fallback and supplied no total view.
  const bool ionic = metadata.ionic && total.extent(0) != 0;
  const auto source_view = sources;
  const auto charges = site_charges;
  Kokkos::parallel_for(
      "oz_long_range_real_fields_zslab",
      Policy(execution, 0, sites * local_cells),
      KOKKOS_LAMBDA(std::size_t index) {
        const std::size_t site = index / local_cells, k = index % local_cells;
        const std::size_t x = k % n, y = (k / n) % n, z = k / (n * n);
        const std::size_t global_z = z_start + z;
        const double px = offset.x + static_cast<double>(x) * spacing;
        const double py = offset.y + static_cast<double>(y) * spacing;
        const double pz = offset.z + static_cast<double>(global_z) * spacing;
        double direct_value = 0.0, total_value = 0.0;
        for (std::size_t source = 0; source < source_count; ++source) {
          const double dx = px - source_view(source, 0);
          const double dy = py - source_view(source, 1);
          const double dz = pz - source_view(source, 2);
          const double radius = Kokkos::fmax(
              floor, Kokkos::hypot(Kokkos::hypot(dx, dy), dz));
          const double charge = source_view(source, 3);
          direct_value += -beta * 14.3996454784255 * charges(site) * charge /
                          radius * Kokkos::erf(radius / eta);
          if (ionic) {
            const double bracket =
                oz_screened_tail_bracket(radius, eta, kappa);
            total_value +=
                -beta * 14.3996454784255 * charges(site) * charge /
                (2.0 * dielectric * radius) * bracket;
          }
        }
        direct(index) = direct_value;
        if (ionic)
          total(index) = total_value;
      });
}
#endif

// Build site-major analytic long-range tails for a local contiguous cell
// range. `direct` is the c^(lr) tail to subtract before convolution and
// `total` is the ionic h^(lr) tail to add after convolution. The neutral
// treatment leaves `total` empty. Device and distributed callers use the
// reciprocal-space helpers above; this function remains the CPU reference.
// Set build_total=false when applying the complete c directly: that response
// already includes its h tail, so allocating/evaluating h^(lr) is unnecessary.
OzLongRangeFields make_oz_long_range_fields(const SolvationRequest &request,
                                            std::size_t begin_cell,
                                            std::size_t cell_count,
                                            bool build_total = true);

} // namespace libsolvent::detail
