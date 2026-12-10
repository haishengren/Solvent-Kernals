#pragma once
#ifdef LIBSOLVENT_CUDA_RISM_ONLY

// The CUDA RISM-only deployment omits the OZ translation units; keep their
// extended-lambda spectrum helpers out of the CUDA compilation.

#else
#include <cstddef>
#include <limits>
#include <stdexcept>
#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace libsolvent::detail {
inline std::size_t oz_spectrum_bytes(std::size_t elements,
                                     std::size_t element_size) {
  if (element_size &&
      elements > std::numeric_limits<std::size_t>::max() / element_size)
    throw std::length_error(
        "OZ response spectrum byte count exceeds addressable storage");
  return elements * element_size;
}

#ifdef LIBSOLVENT_HAS_KOKKOS
// Keep rank-dependent indexing in an ordinary device function. CUDA 12
// restricts the first capture of a view inside an extended lambda's
// if-constexpr branch, even if the branch is known at instantiation.
template<class Spectrum, class Field>
KOKKOS_INLINE_FUNCTION void oz_contract_frequency(
    const Spectrum& response, const Field& input, const Field& output,
    std::size_t i, std::size_t n, std::size_t nx, std::size_t plane,
    std::size_t cells, std::size_t sites) {
  using Complex = typename Field::non_const_value_type;
  Complex value(0.0, 0.0);
  if constexpr (Spectrum::rank == 5) {
    // Single node: [site][z][y][x] with x contiguous.
    const std::size_t target = i / cells, k = i % cells, z = k / plane,
                      y = (k / nx) % n, x = k % nx;
    for (std::size_t source = 0; source < sites; ++source)
      value += response(target, source, z, y, x) * input(source, z, y, x);
    output(target, z, y, x) = value;
  } else {
    // MPI x-slabs: [local_x][y][z][site] with site contiguous.
    const std::size_t target = i % sites, k = i / sites, x = k / plane,
                      y = (k / n) % n, z = k % n;
    for (std::size_t source = 0; source < sites; ++source)
      value += response(x, y, z, target * sites + source) *
               input(x, y, z, source);
    output(x, y, z, target) = value;
  }
}

// Pure frequency-domain response contraction. Radial input is a real View;
// FFT-transformed arbitrary real-space input is a complex View. Field spectra
// remain complex in both cases. Dispatch is resolved before the device launch.
// This named function template avoids nesting a device lambda in a generic
// host lambda, which some CUDA compilers restrict.
template <class Spectrum, class Field>
void apply_oz_response_spectrum(const Spectrum &response, const Field &input,
                                const Field &output, std::size_t n,
                                std::size_t sites,
                                Kokkos::DefaultExecutionSpace execution = {}) {
  static_assert(Spectrum::rank == 4 || Spectrum::rank == 5);
  static_assert(Field::rank == 4);
  using Exec = Kokkos::DefaultExecutionSpace;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
  // The local real transform stores only the nonnegative x frequencies.
  const std::size_t nx = Spectrum::rank == 5 ? input.extent(3) : n;
  const std::size_t plane = n * nx;
  const std::size_t cells = (Spectrum::rank == 5 ? n : response.extent(0)) * plane;
  Kokkos::parallel_for(
      "oz_frequency_response", Policy(execution, 0, sites * cells),
      KOKKOS_LAMBDA(std::size_t i) {
        oz_contract_frequency(response, input, output, i, n, nx, plane, cells, sites);
      });
}
#endif
} // namespace libsolvent::detail

#endif  // LIBSOLVENT_CUDA_RISM_ONLY
