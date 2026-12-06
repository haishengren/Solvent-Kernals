#pragma once

#if defined(LIBSOLVENT_HAS_MPI) && defined(LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED)
#include <Kokkos_Core.hpp>
#include "KokkosFFT_Distributed_MPI_Types.hpp"
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace libsolvent::detail {
// The pinned upstream all2all narrows the entire buffer before dividing by
// peers. Divide/check in size_t so a valid per-peer MPI count stays valid even
// when the complete local send buffer exceeds INT_MAX elements.
template<class View>
void rism_fft_alltoall(const View& send, const View& receive, MPI_Comm comm, int world) {
  static_assert(std::is_same_v<typename View::array_layout, Kokkos::LayoutRight>);
  using Value = typename View::non_const_value_type;
  if (world <= 0 || send.extent(0) != static_cast<std::size_t>(world) ||
      receive.extent(0) != static_cast<std::size_t>(world) || send.size() != receive.size() ||
      !send.span_is_contiguous() || !receive.span_is_contiguous() ||
      send.size()%static_cast<std::size_t>(world) != 0)
    throw std::invalid_argument("RISM FFT all-to-all buffer does not match communicator");
  const std::size_t count = send.size()/static_cast<std::size_t>(world);
  if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::length_error("RISM FFT per-peer MPI count exceeds int range");
  const auto datatype = KokkosFFT::Distributed::Impl::mpi_datatype_v<Value>;
  MPI_Alltoall(send.data(), static_cast<int>(count), datatype, receive.data(),
               static_cast<int>(count), datatype, comm);
}
} // namespace libsolvent::detail
#endif
