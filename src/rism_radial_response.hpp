#pragma once

#ifdef LIBSOLVENT_CUDA_RISM_ONLY

// The CUDA RISM-only deployment omits the Ornstein-Zernike translation units;
// their radial response helpers are intentionally not parsed by nvcc.

#else

#include "libsolvent/types.hpp"
#include "rism_oz_spectrum.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>
#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace libsolvent::detail {

inline bool has_radial_response(const SolventParameters& solvent) {
  return !solvent.rism_radial_susceptibility.values.empty();
}

#ifdef LIBSOLVENT_HAS_KOKKOS
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
double radial_sample_coordinate(std::size_t n, double spacing, double wave_spacing,
                                std::size_t x, std::size_t y, std::size_t z) {
  const double fx = static_cast<double>(x < n-x ? x : n-x);
  const double fy = static_cast<double>(y < n-y ? y : n-y);
  const double fz = static_cast<double>(z < n-z ? z : n-z);
  const double step = (2.0*std::numbers::pi/static_cast<double>(n))/spacing;
  // Validated grid extents fit n^3 in the vector range, hence these squared
  // integer-frequency coordinates are safely representable as doubles.
#ifdef LIBSOLVENT_HAS_KOKKOS
  return Kokkos::sqrt(fx*fx+fy*fy+fz*fz)*step/wave_spacing;
#else
  return std::sqrt(fx*fx+fy*fy+fz*fz)*step/wave_spacing;
#endif
}

inline double radial_response_value(const RismRadialSusceptibility& response,
                                    std::size_t pair, std::size_t n, double spacing,
                                    std::size_t x, std::size_t y, std::size_t z) {
  const double sample = radial_sample_coordinate(n,spacing,response.wave_number_spacing,x,y,z);
  // Coverage is checked at the entry point. Clamp only endpoint roundoff.
  const double last = static_cast<double>(response.sample_count-1);
  const std::size_t base = pair*response.sample_count;
  if (sample >= last) return response.values[base+response.sample_count-1];
  const auto lower = static_cast<std::size_t>(sample);
  const double fraction = sample-static_cast<double>(lower);
  return (1.0-fraction)*response.values[base+lower] + fraction*response.values[base+lower+1];
}

#ifdef LIBSOLVENT_HAS_KOKKOS
// Fill serial [target][source][z][y][x] or MPI [local_x][y][z][pair]
// spectra directly in the execution space. Only the radial table is uploaded.
template<class Spectrum>
KOKKOS_INLINE_FUNCTION void oz_store_radial(const Spectrum& spectrum, std::size_t target,
    std::size_t source, std::size_t z, std::size_t y, std::size_t x,
    std::size_t pair, double value) {
  using Value = typename Spectrum::non_const_value_type;
  if constexpr (Spectrum::rank == 5) spectrum(target,source,z,y,x) = Value(value);
  else spectrum(x,y,z,pair) = Value(value);
}

template <class Spectrum>
void fill_oz_radial_spectrum(const SolvationRequest& request,const Spectrum& spectrum,
                            std::size_t x_begin = 0,
                            Kokkos::DefaultExecutionSpace execution = {}) {
  static_assert(Spectrum::rank == 4 || Spectrum::rank == 5);
  using Exec = Kokkos::DefaultExecutionSpace;
  using Policy = Kokkos::RangePolicy<Exec,Kokkos::IndexType<std::size_t>>;
  const auto& response = request.solvent.rism_radial_susceptibility;
  const std::size_t n = std::max<std::size_t>(request.grid_points,4),
                    sites = request.solvent.rism_sites.size(), samples = response.sample_count;
  std::size_t local_x = n;
  if constexpr (Spectrum::rank == 5) {
    if (x_begin != 0 || spectrum.extent(0) != sites || spectrum.extent(1) != sites ||
        spectrum.extent(2) != n || spectrum.extent(3) != n || spectrum.extent(4) != n / 2 + 1)
      throw std::invalid_argument("OZ radial serial spectrum shape mismatch");
    local_x = spectrum.extent(4);
  } else {
    local_x = spectrum.extent(0);
    if (x_begin > n || local_x > n-x_begin || spectrum.extent(1) != n ||
        spectrum.extent(2) != n || spectrum.extent(3) != sites*sites)
      throw std::invalid_argument("OZ radial MPI spectrum shape mismatch");
  }
  Kokkos::View<double*> values("oz_radial_samples",response.values.size());
  auto host = Kokkos::create_mirror_view(values);
  for (std::size_t i = 0; i < response.values.size(); ++i) host(i) = response.values[i];
  Kokkos::deep_copy(execution,values,host);
  const double spacing = request.grid_spacing, wave_spacing = response.wave_number_spacing,
               last_sample = static_cast<double>(samples-1);
  Kokkos::parallel_for("oz_radial_spectrum",Policy(execution,0,local_x*n*n),
    KOKKOS_LAMBDA(std::size_t cell) {
      // Local half-grids have x contiguous; the slab layout has z contiguous.
      const std::size_t x = Spectrum::rank == 5 ? cell%local_x : cell/(n*n);
      const std::size_t y = Spectrum::rank == 5 ? (cell/local_x)%n : (cell/n)%n;
      const std::size_t z = Spectrum::rank == 5 ? cell/(local_x*n) : cell%n;
      const double coordinate = radial_sample_coordinate(n,spacing,wave_spacing,x_begin+x,y,z);
      const bool endpoint = coordinate >= last_sample;
      const std::size_t lower = endpoint ? samples-1 : static_cast<std::size_t>(coordinate);
      const double fraction = endpoint ? 0.0 : coordinate-static_cast<double>(lower);
      // Wave number/index calculation is shared across every site pair.
      for (std::size_t target = 0; target < sites; ++target)
        for (std::size_t source = 0; source < sites; ++source) {
          const std::size_t pair = target*sites+source, first = pair*samples+lower;
          const double value = endpoint ? values(first) :
              (1.0-fraction)*values(first)+fraction*values(first+1);
          oz_store_radial(spectrum,target,source,z,y,x,pair,value);
        }
    });
  execution.fence("OZ radial spectrum construction complete");
}
#endif

// Small-grid CPU reference for radial input. Separable direct DFTs require
// O(S*N^4) arithmetic per response application and no external FFT library.
// Production FFT paths use CPM-managed Kokkos-FFT.
class RadialReferenceConvolution {
  using Complex = std::complex<double>;
  std::size_t n_, cells_, sites_;
  std::vector<double> response_;
  std::vector<Complex> roots_, field_, scratch_;

  void transform(bool inverse) {
    for (const std::size_t stride : {std::size_t{1}, n_, n_*n_}) {
      for (std::size_t site = 0; site < sites_; ++site)
        for (std::size_t block = 0; block < cells_; block += n_*stride)
          for (std::size_t offset = 0; offset < stride; ++offset)
            for (std::size_t frequency = 0; frequency < n_; ++frequency) {
              Complex sum{};
              for (std::size_t sample = 0; sample < n_; ++sample) {
                const Complex root = roots_[frequency*n_+sample];
                sum += field_[site*cells_+block+offset+sample*stride] *
                       (inverse ? std::conj(root) : root);
              }
              scratch_[site*cells_+block+offset+frequency*stride] =
                  inverse ? sum/static_cast<double>(n_) : sum;
            }
      field_.swap(scratch_);
    }
  }
public:
  explicit RadialReferenceConvolution(const SolvationRequest& request)
      : n_(std::max<std::size_t>(request.grid_points, 4)), cells_(n_*n_*n_),
        sites_(request.solvent.rism_sites.size()), response_(sites_*sites_*cells_),
        roots_(n_*n_), field_(sites_*cells_), scratch_(sites_*cells_) {
    for (std::size_t pair = 0; pair < sites_*sites_; ++pair)
      for (std::size_t k = 0; k < cells_; ++k)
        response_[pair*cells_+k] = radial_response_value(
            request.solvent.rism_radial_susceptibility, pair, n_, request.grid_spacing,
            k%n_, (k/n_)%n_, k/(n_*n_));
    for (std::size_t frequency = 0; frequency < n_; ++frequency)
      for (std::size_t sample = 0; sample < n_; ++sample) {
        const double angle = -2.0*std::numbers::pi*static_cast<double>(frequency)*
                             static_cast<double>(sample)/static_cast<double>(n_);
        roots_[frequency*n_+sample] = {std::cos(angle), std::sin(angle)};
      }
  }
  std::size_t spectrum_bytes() const {
    return oz_spectrum_bytes(response_.size(),sizeof(double));
  }
  void apply(const std::vector<double>& c, std::vector<double>& h) {
    apply(c.data(),h.data());
  }
  void apply(const double* c, double* h) {
    for (std::size_t i = 0; i < field_.size(); ++i) field_[i] = c[i];
    transform(false);
    for (std::size_t target = 0; target < sites_; ++target)
      for (std::size_t k = 0; k < cells_; ++k) {
        Complex sum{};
        for (std::size_t source = 0; source < sites_; ++source)
          sum += response_[(target*sites_+source)*cells_+k]*field_[source*cells_+k];
        scratch_[target*cells_+k] = sum;
      }
    field_.swap(scratch_);
    transform(true);
    for (std::size_t i = 0; i < field_.size(); ++i) h[i] = field_[i].real();
  }
};
} // namespace libsolvent::detail

#endif  // LIBSOLVENT_CUDA_RISM_ONLY
