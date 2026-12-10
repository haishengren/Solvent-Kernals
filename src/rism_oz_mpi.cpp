#include "rism_fft_mpi_transport.hpp"
#include "rism_long_range.hpp"
#include "rism_oz_device_physics.hpp"
#include "rism_oz_internal.hpp"
#include "rism_oz_mixing.hpp"
#include "rism_oz_spectrum.hpp"
#include "rism_radial_response.hpp"
#include "libsolvent/partition.hpp"
#include "libsolvent/validation.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <cstdlib>
#include <tuple>
#include <utility>
#include <vector>

#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent::detail {
namespace {
bool heterogeneous_mpi_accelerators_enabled() {
  const char *value = std::getenv("LIBSOLVENT_ALLOW_HETEROGENEOUS_MPI");
  if (value == nullptr) return false;
  return std::string(value) == "1" || std::string(value) == "true" ||
         std::string(value) == "TRUE" || std::string(value) == "on" ||
         std::string(value) == "ON";
}

void agree_oz_mpi_compilation() {
#ifdef LIBSOLVENT_HAS_MPI
  if (!mpi_runtime_initialized())
    throw std::runtime_error("OZ MPI requires active MPI_Init");
  // This collective is available even in an MPI binary built without the
  // distributed FFT backend. All MPMD ranks must reach it before the capable
  // ranks enter the request/layout collectives below.
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED
  int supported = 1;
#else
  int supported = 0;
#endif
  MPI_Allreduce(MPI_IN_PLACE, &supported, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!supported)
    throw std::runtime_error(
        "OZ MPI requires the distributed Kokkos-FFT build on every rank");
#else
  throw std::runtime_error("OZ MPI requires MPI and the distributed Kokkos-FFT build");
#endif
}
} // namespace
} // namespace libsolvent::detail

#if defined(LIBSOLVENT_HAS_MPI) &&                                             \
    defined(LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED)
#include "KokkosFFT_Distributed_All2All.hpp"
#include "KokkosFFT_Distributed_Extents.hpp"
#include "KokkosFFT_Distributed_MPI_Comm.hpp"
#include "KokkosFFT_Distributed_MPI_Extents.hpp"
#include "KokkosFFT_Distributed_PackUnpack.hpp"
#include "KokkosFFT_Distributed_TransBlock.hpp"
#include <KokkosFFT.hpp>

namespace libsolvent::detail {
namespace {
using Exec = Kokkos::DefaultExecutionSpace;
using Complex = Kokkos::complex<double>;
using Fields = Kokkos::View<Complex ****, Kokkos::LayoutRight>;
using Buffer = Kokkos::View<Complex *****, Kokkos::LayoutRight>;
using HostBuffer =
    Kokkos::View<Complex *****, Kokkos::LayoutRight, Kokkos::HostSpace>;
using Comm = KokkosFFT::Distributed::Impl::ScopedMPIComm<Exec>;
using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;

// One set of FFT fields and transpose buffers is reused in both directions.
// Batch is the innermost coordinate; all sites share each all-to-all.
class SlabFFT {
  using Plan2 = KokkosFFT::Plan<Exec, Fields, Fields, 2>;
  using Plan1 = KokkosFFT::Plan<Exec, Fields, Fields, 1>;
  Exec execution_;
  std::array<std::size_t, 5> buffer_shape_;
  Buffer send_, receive_;
  HostBuffer host_send_, host_receive_;
  bool direct_;
  std::unique_ptr<Plan2> forward_xy_, backward_xy_;
  std::unique_ptr<Plan1> forward_z_, backward_z_;

  template <class Before, class After>
  void transpose(const Fields &input, const Fields &output, const Comm &comm,
                 KokkosFFT::Direction direction, Before before, After after) {
    constexpr std::array<std::size_t, 4> identity{0, 1, 2, 3};
    const bool forward = direction == KokkosFFT::Direction::forward;
    bool valid = true;
    try {
      // Include the preceding local FFT in the same preparation phase as
      // packing/staging. Every rank must finish it before any all-to-all.
      before();
      KokkosFFT::Distributed::Impl::pack(execution_, input, send_, identity,
                                         forward ? 0 : 2);
      execution_.fence("OZ before MPI transpose");
      if (!direct_)
        Kokkos::deep_copy(host_send_, send_);
      auto validate_buffers = [&](const auto &send, const auto &receive) {
        const int world = comm.size();
        if (world <= 0 || send.extent(0) != static_cast<std::size_t>(world) ||
            receive.extent(0) != static_cast<std::size_t>(world) ||
            send.size() != receive.size() || !send.span_is_contiguous() ||
            !receive.span_is_contiguous() ||
            send.size() % static_cast<std::size_t>(world) != 0)
          throw std::invalid_argument("OZ FFT transpose buffer does not match communicator");
        if (send.size() / static_cast<std::size_t>(world) >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
          throw std::length_error("OZ FFT per-peer MPI count exceeds int range");
      };
      if (direct_)
        validate_buffers(send_, receive_);
      else
        validate_buffers(host_send_, host_receive_);
    } catch (...) {
      valid = false;
    }
    oz_collective_status(valid, true,
                         "OZ local FFT or transpose preparation failed on a rank");
    if (direct_)
      rism_fft_alltoall(send_, receive_, comm.comm(), comm.size());
    else
      rism_fft_alltoall(host_send_, host_receive_, comm.comm(), comm.size());
    valid = true;
    try {
      if (!direct_)
        Kokkos::deep_copy(receive_, host_receive_);
      execution_.fence("OZ after MPI transpose");
      KokkosFFT::Distributed::Impl::unpack(execution_, receive_, output, identity,
                                           forward ? 2 : 0);
      after();
      execution_.fence("OZ local FFT after transpose complete");
    } catch (...) {
      valid = false;
    }
    oz_collective_status(valid, true,
                         "OZ transpose completion or local FFT failed on a rank");
  }

public:
  std::array<std::size_t, 4> z_shape{}, x_shape{}, z_start{}, x_start{};
  Fields z_input, z_work, x_work, x_frequency;

  SlabFFT(std::size_t n, std::size_t batch, int world, bool direct)
      : direct_(direct) {
    const std::array<std::size_t, 4> global{n, n, n, batch};
    const std::array<std::size_t, 4> z_topology{
        1, 1, static_cast<std::size_t>(world), 1};
    const std::array<std::size_t, 4> x_topology{static_cast<std::size_t>(world),
                                                1, 1, 1};
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const auto slab = partition_z_slab(n, 0, rank, world);
    // These fixed slab topologies use the same quotient/remainder layout as
    // Kokkos-FFT. Compute their starts locally: the upstream starts helper
    // enters an all-gather during otherwise local workspace construction.
    z_shape = {n, n, slab.interior_z, batch};
    z_start = {0, 0, slab.global_z_begin, 0};
    x_shape = {slab.interior_z, n, n, batch};
    x_start = {slab.global_z_begin, 0, 0, 0};
    buffer_shape_ = KokkosFFT::Distributed::Impl::compute_buffer_extents<
        Kokkos::LayoutRight>(global, z_topology, x_topology);
    std::size_t count = 1;
    for (const auto extent : buffer_shape_) {
      if (extent != 0 &&
          count > (std::numeric_limits<std::size_t>::max() / sizeof(Complex)) /
                      extent)
        throw std::length_error("OZ transpose buffer byte size overflow");
      count *= extent;
    }
    const std::size_t per_peer = count / static_cast<std::size_t>(world) +
                                 (count % static_cast<std::size_t>(world) != 0);
    if (per_peer > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::length_error("OZ FFT transpose exceeds MPI int count range");
    send_ = Buffer(
        "oz_transpose_send",
        KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(buffer_shape_));
    receive_ = Buffer(
        "oz_transpose_receive",
        KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(buffer_shape_));
    if (!direct_) {
      host_send_ = HostBuffer(
          "oz_transpose_host_send",
          KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(buffer_shape_));
      host_receive_ = HostBuffer(
          "oz_transpose_host_receive",
          KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(buffer_shape_));
    }
    z_input =
        Fields("oz_fft_z",
               KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(z_shape));
    z_work =
        Fields("oz_fft_xy",
               KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(z_shape));
    x_work =
        Fields("oz_fft_x",
               KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(x_shape));
    x_frequency =
        Fields("oz_fft_xyz",
               KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(x_shape));
    forward_xy_ = std::make_unique<Plan2>(execution_, z_input, z_work,
                                          KokkosFFT::Direction::forward,
                                          KokkosFFT::axis_type<2>{0, 1});
    backward_xy_ = std::make_unique<Plan2>(execution_, z_work, z_input,
                                           KokkosFFT::Direction::backward,
                                           KokkosFFT::axis_type<2>{0, 1});
    forward_z_ = std::make_unique<Plan1>(execution_, x_work, x_frequency,
                                         KokkosFFT::Direction::forward,
                                         KokkosFFT::axis_type<1>{2});
    backward_z_ = std::make_unique<Plan1>(execution_, x_frequency, x_work,
                                          KokkosFFT::Direction::backward,
                                          KokkosFFT::axis_type<1>{2});
  }
  template <class Prepare>
  void forward(const Comm &comm, Prepare prepare) {
    transpose(z_work, x_work, comm, KokkosFFT::Direction::forward,
        [&] { prepare();
              forward_xy_->execute_impl(z_input, z_work,
                                       KokkosFFT::Normalization::backward); },
        [&] { forward_z_->execute_impl(x_work, x_frequency,
                                      KokkosFFT::Normalization::backward); });
  }
  void forward(const Comm &comm) { forward(comm, [] {}); }
  template <class Prepare>
  void inverse(const Fields &frequency, const Comm &comm, Prepare prepare) {
    transpose(x_work, z_work, comm, KokkosFFT::Direction::backward,
        [&] { prepare();
              backward_z_->execute_impl(frequency, x_work,
                                       KokkosFFT::Normalization::backward); },
        [&] { backward_xy_->execute_impl(z_work, z_input,
                                        KokkosFFT::Normalization::backward); });
  }
  void inverse(const Fields &frequency, const Comm &comm) {
    inverse(frequency, comm, [] {});
  }
};

void validate_rank_local_reciprocity(const SolvationRequest &request,
                                     std::size_t n, int rank, int world,
                                     const GridTile &local_tile) {
  const auto &response = request.solvent.rism_bulk_susceptibility_local;
  const std::size_t sites = request.solvent.rism_sites.size();
  const std::size_t local_z = local_tile.interior_z;
  const std::size_t plane = n * n;
  const std::size_t pairs = sites * sites;
  const std::size_t pair_plane = pairs * plane;

  // Exchange only the z planes needed to check the reversed periodic point.
  // The response remains rank-local; the temporary receive buffer has the
  // same order of magnitude as one local response slab.
  bool allocated = true;
  std::vector<unsigned long long> slab_metadata;
  std::vector<std::size_t> plane_counts, send_offsets, recv_offsets,
      remote_plane_index;
  std::vector<int> send_counts, recv_counts, send_displacements,
      recv_displacements;
  std::vector<double> send_values, receive_values;
  try {
    slab_metadata.resize(static_cast<std::size_t>(2) * world);
    plane_counts.resize(world);
    send_offsets.resize(static_cast<std::size_t>(world) + 1);
    recv_offsets.resize(static_cast<std::size_t>(world) + 1);
    send_counts.resize(world);
    recv_counts.resize(world);
    send_displacements.resize(world);
    recv_displacements.resize(world);
    remote_plane_index.assign(n, std::numeric_limits<std::size_t>::max());
    send_values.resize(response.size());
    receive_values.resize(response.size());
  } catch (...) {
    allocated = false;
  }
  int allocation_status = allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &allocation_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!allocation_status)
    throw std::runtime_error(
        "rank-local OZ reciprocity validation allocation failed on a rank");

  const unsigned long long local_metadata[2] = {
      static_cast<unsigned long long>(local_tile.global_z_begin),
      static_cast<unsigned long long>(local_tile.interior_z)};
  MPI_Allgather(local_metadata, 2, MPI_UNSIGNED_LONG_LONG,
                slab_metadata.data(), 2, MPI_UNSIGNED_LONG_LONG,
                MPI_COMM_WORLD);
  const auto reverse_index = [n](std::size_t index) {
    return index == 0 ? std::size_t{0} : n - index;
  };
  const auto owner = [&](std::size_t z) {
    for (int candidate = 0; candidate < world; ++candidate) {
      const std::size_t begin = static_cast<std::size_t>(
          slab_metadata[2 * static_cast<std::size_t>(candidate)]);
      const std::size_t extent = static_cast<std::size_t>(
          slab_metadata[2 * static_cast<std::size_t>(candidate) + 1]);
      if (z >= begin && z - begin < extent) return candidate;
    }
    return -1;
  };

  bool layout_valid = true;
  for (std::size_t z = local_tile.global_z_begin;
       z < local_tile.global_z_begin + local_z; ++z) {
    const int destination = owner(reverse_index(z));
    if (destination < 0) {
      layout_valid = false;
      continue;
    }
    ++plane_counts[static_cast<std::size_t>(destination)];
  }
  int layout_status = layout_valid ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!layout_status)
    throw std::runtime_error(
        "rank-local OZ reciprocity validation found an uncovered z plane");

  // MPI_Alltoallv uses int counts.  If one response message cannot be
  // represented, retain the loader's producer-side contract rather than
  // rejecting a valid large response solely because validation is optional.
  bool countable = pair_plane <= static_cast<std::size_t>(std::numeric_limits<int>::max());
  for (int destination = 0; destination < world && countable; ++destination) {
    const auto planes = plane_counts[static_cast<std::size_t>(destination)];
    countable = planes <=
        static_cast<std::size_t>(std::numeric_limits<int>::max()) / pair_plane;
  }
  int countable_status = countable ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &countable_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!countable_status) return;

  std::size_t send_total = 0;
  bool send_overflow = false;
  for (int destination = 0; destination < world; ++destination) {
    const std::size_t count =
        plane_counts[static_cast<std::size_t>(destination)] * pair_plane;
    if (send_total > std::numeric_limits<std::size_t>::max() - count) {
      send_overflow = true;
      send_offsets[static_cast<std::size_t>(destination)] = send_total;
      continue;
    }
    send_counts[static_cast<std::size_t>(destination)] =
        static_cast<int>(count);
    send_offsets[static_cast<std::size_t>(destination)] = send_total;
    send_total += count;
  }
  send_offsets.back() = send_total;
  bool send_layout_valid = !send_overflow && send_total == response.size() &&
                           send_total <=
                               static_cast<std::size_t>(std::numeric_limits<int>::max());
  int send_layout_status = send_layout_valid ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &send_layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!send_layout_status)
    throw std::invalid_argument(
        "rank-local OZ response size or MPI displacement exceeds the supported range");
  for (int destination = 0; destination < world; ++destination)
    send_displacements[static_cast<std::size_t>(destination)] =
        static_cast<int>(send_offsets[static_cast<std::size_t>(destination)]);

  MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT,
               MPI_COMM_WORLD);
  std::size_t receive_total = 0;
  bool receive_overflow = false;
  for (int source = 0; source < world; ++source) {
    const int count = recv_counts[static_cast<std::size_t>(source)];
    if (count < 0 ||
        receive_total > std::numeric_limits<std::size_t>::max() -
                             static_cast<std::size_t>(std::max(count, 0))) {
      receive_overflow = true;
      recv_offsets[static_cast<std::size_t>(source)] = receive_total;
      continue;
    }
    recv_offsets[static_cast<std::size_t>(source)] = receive_total;
    receive_total += static_cast<std::size_t>(count);
  }
  recv_offsets.back() = receive_total;
  bool receive_layout_valid = !receive_overflow && receive_total == response.size() &&
                              receive_total <=
                                  static_cast<std::size_t>(std::numeric_limits<int>::max());
  int receive_layout_status = receive_layout_valid ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &receive_layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!receive_layout_status)
    throw std::invalid_argument(
        "rank-local OZ reciprocity exchange size or MPI displacement exceeds the supported range");
  for (int source = 0; source < world; ++source)
    recv_displacements[static_cast<std::size_t>(source)] =
        static_cast<int>(recv_offsets[static_cast<std::size_t>(source)]);

  for (int destination = 0; destination < world; ++destination) {
    std::size_t packed_plane = 0;
    for (std::size_t z = local_tile.global_z_begin;
         z < local_tile.global_z_begin + local_z; ++z) {
      if (owner(reverse_index(z)) != destination) continue;
      const std::size_t local_z_index = z - local_tile.global_z_begin;
      const std::size_t offset =
          send_offsets[static_cast<std::size_t>(destination)] +
          packed_plane * pair_plane;
      for (std::size_t pair = 0; pair < pairs; ++pair) {
        std::copy_n(response.data() + pair * local_z * plane +
                        local_z_index * plane,
                    plane, send_values.data() + offset + pair * plane);
      }
      ++packed_plane;
    }
  }

  MPI_Alltoallv(send_values.data(), send_counts.data(),
                send_displacements.data(), MPI_DOUBLE, receive_values.data(),
                recv_counts.data(), recv_displacements.data(), MPI_DOUBLE,
                MPI_COMM_WORLD);

  for (int source = 0; source < world; ++source) {
    std::size_t packed_plane = 0;
    const std::size_t begin = static_cast<std::size_t>(
        slab_metadata[2 * static_cast<std::size_t>(source)]);
    const std::size_t extent = static_cast<std::size_t>(
        slab_metadata[2 * static_cast<std::size_t>(source) + 1]);
    for (std::size_t z = begin; z < begin + extent; ++z) {
      if (owner(reverse_index(z)) != rank) continue;
      remote_plane_index[z] = packed_plane++;
    }
  }

  bool reciprocal = true;
  for (std::size_t local_z_index = 0;
       local_z_index < local_z && reciprocal; ++local_z_index) {
    const std::size_t z = local_tile.global_z_begin + local_z_index;
    const std::size_t reversed_z = reverse_index(z);
    const int source = owner(reversed_z);
    const std::size_t remote_plane = remote_plane_index[reversed_z];
    if (source < 0 || remote_plane == std::numeric_limits<std::size_t>::max()) {
      reciprocal = false;
      break;
    }
    for (std::size_t target = 0; target < sites && reciprocal; ++target) {
      for (std::size_t source_site = 0; source_site < sites && reciprocal;
           ++source_site) {
        const double left_density =
            request.solvent.rism_sites[target].bulk_density;
        const double right_density =
            request.solvent.rism_sites[source_site].bulk_density;
        const std::size_t local_pair = target * sites + source_site;
        const std::size_t remote_pair = source_site * sites + target;
        for (std::size_t y = 0; y < n && reciprocal; ++y) {
          for (std::size_t x = 0; x < n; ++x) {
            const std::size_t local_offset =
                local_pair * local_z * plane + local_z_index * plane +
                y * n + x;
            const std::size_t remote_offset =
                recv_offsets[static_cast<std::size_t>(source)] +
                remote_plane * pair_plane + remote_pair * plane +
                reverse_index(y) * n + reverse_index(x);
            const double left = left_density * response[local_offset];
            const double right = right_density * receive_values[remote_offset];
            if (!std::isfinite(left) || !std::isfinite(right) ||
                std::abs(left - right) >
                    1.0e-10 * std::max({1.0e-14, std::abs(left),
                                         std::abs(right)})) {
              reciprocal = false;
              break;
            }
          }
        }
      }
    }
  }
  int reciprocal_status = reciprocal ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &reciprocal_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!reciprocal_status)
    throw std::invalid_argument(
        "rank-local OZ susceptibility violates density-weighted reciprocity");
}

void agree_oz_request_before_validation_impl(const SolvationRequest &request) {
  int world = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const bool local_response =
      !request.solvent.rism_bulk_susceptibility_local.empty() ||
      request.solvent.rism_bulk_susceptibility_local_z_begin != 0 ||
      request.solvent.rism_bulk_susceptibility_local_z_extent != 0;
  const unsigned long long controls[23] = {
      n,
      request.solvent.rism_sites.size(),
      request.molecule.atoms.size(),
      electrostatic_source_count(request),
      request.max_iterations,
      static_cast<unsigned>(request.rism_closure),
      static_cast<unsigned>(request.derivatives),
      static_cast<unsigned>(request.rism_equation),
      static_cast<unsigned>(request.rism_iteration.acceleration),
      request.rism_iteration.acceleration == RismAcceleration::DIIS
          ? request.rism_iteration.history
          : 0,
      request.rism_iteration.acceleration == RismAcceleration::DIIS
          ? request.rism_iteration.warmup
          : 0,
      static_cast<unsigned>(request.rism_long_range_treatment),
      request.rism_apply_xvv_k0_correction ? 1ULL : 0ULL,
      local_response ? 1ULL : 0ULL,
      request.solvent.rism_bulk_susceptibility.size(),
      request.solvent.rism_radial_susceptibility.sample_count,
      request.solvent.rism_radial_susceptibility.values.size(),
      static_cast<unsigned>(request.parallel.backend),
      static_cast<unsigned>(request.parallel.accelerator),
      static_cast<unsigned>(request.parallel.halo_transport),
      request.parallel.deterministic ? 1ULL : 0ULL,
      request.parallel.distributed_fft ? 1ULL : 0ULL,
      request.parallel.tile_size};
  // Local response lengths and z ranges follow each rank's decomposition;
  // they are validated collectively below, rather than required to be equal.
  unsigned long long smallest[23]{}, largest[23]{};
  MPI_Allreduce(controls, smallest, 23, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(controls, largest, 23, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                MPI_COMM_WORLD);
  for (int i = 0; i < 23; ++i) {
    // Heterogeneous MPMD jobs may use a host Kokkos build on CPU ranks and a
    // CUDA Kokkos build on GPU ranks.  They still share the same MPI backend,
    // distributed FFT, halo mode and physical request.  Keep the strict
    // accelerator agreement as the default and require an explicit opt-in
    // for this deployment mode.
    if (heterogeneous_mpi_accelerators_enabled() && i == 18) continue;
    if (smallest[i] != largest[i])
      throw std::invalid_argument(
          "OZ MPI ranks disagree on dimensions, response layout or controls");
  }
  const int topology_valid =
      world > 0 && static_cast<std::size_t>(world) <= n ? 1 : 0;
  int topology_status = topology_valid;
  MPI_Allreduce(MPI_IN_PLACE, &topology_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!topology_status)
    throw std::invalid_argument(
        "OZ MPI FFT requires grid_points >= MPI world size");
  const bool diis = request.rism_iteration.acceleration == RismAcceleration::DIIS;
  const double parameters[17] = {
      request.grid_spacing,
      request.solvent.temperature,
      request.rism_mixing,
      request.convergence_threshold,
      request.rism_minimum_distance,
      diis ? request.rism_iteration.regularization : 0.0,
      diis ? request.rism_iteration.coefficient_limit : 0.0,
      diis ? request.rism_iteration.restart_factor : 0.0,
      request.rism_grid_center.x,
      request.rism_grid_center.y,
      request.rism_grid_center.z,
      request.solvent.dielectric,
      request.rism_charge_smearing,
      request.solvent.rism_inverse_debye_length,
      request.solvent.rism_compressibility,
      request.solvent.rism_charge_smearing,
      request.solvent.ionic_strength};
  bool finite = true;
  for (double value : parameters) finite = finite && std::isfinite(value);
  for (const auto &atom : request.molecule.atoms) {
    finite = finite && std::isfinite(atom.charge) &&
             std::isfinite(atom.position.x) && std::isfinite(atom.position.y) &&
             std::isfinite(atom.position.z) && std::isfinite(atom.rism_lj_sigma) &&
             std::isfinite(atom.rism_lj_epsilon);
  }
  for (const auto &site : request.solvent.rism_sites) {
    finite = finite && std::isfinite(site.charge) &&
             std::isfinite(site.bulk_density) &&
             std::isfinite(site.correlation_length) &&
             std::isfinite(site.lj_sigma) && std::isfinite(site.lj_epsilon);
  }
  for_each_electrostatic_source(
      request, [&](const Vec3 &position, double charge) {
        finite = finite && std::isfinite(position.x) &&
                 std::isfinite(position.y) && std::isfinite(position.z) &&
                 std::isfinite(charge);
      });
  for (const auto &point : request.electron_density) {
    finite = finite && std::isfinite(point.position.x) &&
             std::isfinite(point.position.y) && std::isfinite(point.position.z) &&
             std::isfinite(point.density) && std::isfinite(point.weight);
  }
  finite = finite &&
           std::isfinite(request.solvent.rism_inverse_debye_length) &&
           std::isfinite(request.solvent.rism_compressibility) &&
           std::isfinite(request.solvent.rism_charge_smearing) &&
           std::isfinite(request.solvent.rism_radial_susceptibility
                             .wave_number_spacing);
  const auto check_finite_values = [&](const std::vector<double> &values) {
    for (double value : values) finite = finite && std::isfinite(value);
  };
  check_finite_values(request.solvent.rism_background_correction);
  check_finite_values(request.solvent.rism_delhv0);
  check_finite_values(request.solvent.rism_delhv0_dt);
  check_finite_values(request.solvent.rism_species_charges);
  check_finite_values(request.solvent.rism_direct_correlation);
  check_finite_values(request.solvent.rism_convolution_kernel);
  check_finite_values(request.solvent.rism_site_convolution_kernels);
  check_finite_values(request.solvent.rism_bulk_susceptibility);
  check_finite_values(request.solvent.rism_bulk_susceptibility_local);
  check_finite_values(request.solvent.rism_radial_susceptibility.values);
  int finite_status = finite ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &finite_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!finite_status)
    throw std::invalid_argument(
        "OZ MPI request contains non-finite physical data on a rank");
  double minimum[17]{}, maximum[17]{};
  MPI_Allreduce(parameters, minimum, 17, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(parameters, maximum, 17, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  for (int i = 0; i < 17; ++i) {
    if (minimum[i] != maximum[i])
      throw std::invalid_argument(
          "OZ MPI ranks disagree on physical or convergence settings");
  }
  const int local_fft =
      use_kokkos(request.parallel) && request.parallel.distributed_fft ? 1 : 0;
  int smallest_fft = 0, largest_fft = 0;
  MPI_Allreduce(&local_fft, &smallest_fft, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local_fft, &largest_fft, 1, MPI_INT, MPI_MAX,
                MPI_COMM_WORLD);
  if (smallest_fft != largest_fft || !smallest_fft)
    throw std::invalid_argument(
        "OZ MPI requires initialized Kokkos and distributed FFT on every rank");

  // Keep invalid rank-local ranges, metadata lengths and physical bounds from
  // diverging into validation on one rank and a later collective on another.
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::array<char, 4097> message{};
  int valid = 1;
  try {
    validate_request(request);
    validate_parallel_backend(request.parallel);
    validate_rism_request(request);
  } catch (const std::exception &exception) {
    valid = 0;
    std::strncpy(message.data(), exception.what(), message.size() - 1);
  } catch (...) {
    valid = 0;
    std::strcpy(message.data(), "unknown OZ request validation error");
  }
  int world_size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  const int candidate = valid ? world_size : rank;
  int first_failure = world_size;
  MPI_Allreduce(&candidate, &first_failure, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (first_failure != world_size) {
    int length = rank == first_failure
                     ? static_cast<int>(std::strlen(message.data()))
                     : 0;
    MPI_Bcast(&length, 1, MPI_INT, first_failure, MPI_COMM_WORLD);
    MPI_Bcast(message.data(), length, MPI_CHAR, first_failure,
              MPI_COMM_WORLD);
    throw std::invalid_argument(
        std::string("OZ MPI request validation failed: ") + message.data());
  }
}

void agree_control(const SolvationRequest &request, std::size_t n, int world) {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (world <= 0 || static_cast<std::size_t>(world) > n)
    throw std::invalid_argument(
        "OZ MPI FFT requires grid_points >= MPI world size");
  const bool local_response =
      !request.solvent.rism_bulk_susceptibility_local.empty() ||
      request.solvent.rism_bulk_susceptibility_local_z_begin != 0 ||
      request.solvent.rism_bulk_susceptibility_local_z_extent != 0;
  int local_response_flag = local_response ? 1 : 0;
  int local_response_min = 0, local_response_max = 0;
  MPI_Allreduce(&local_response_flag, &local_response_min, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local_response_flag, &local_response_max, 1, MPI_INT, MPI_MAX,
                MPI_COMM_WORLD);
  if (local_response_min != local_response_max)
    throw std::invalid_argument(
        "OZ MPI ranks disagree on complete versus rank-local susceptibility input");
  const auto local_tile = partition_z_slab(n, 0, rank, world);
  const bool plane_representable =
      n != 0 && n <= std::numeric_limits<std::size_t>::max() / n;
  const std::size_t plane = plane_representable ? n * n : 0;
  bool local_shape = true;
  if (local_response) {
    const std::size_t site_count = request.solvent.rism_sites.size();
    const bool pair_count_representable =
        site_count != 0 &&
        site_count <= std::numeric_limits<std::size_t>::max() / site_count;
    const std::size_t pairs = pair_count_representable
                                  ? site_count * site_count
                                  : 0;
    const bool local_cells_representable =
        local_tile.interior_z == 0 ||
        plane <= std::numeric_limits<std::size_t>::max() /
                     local_tile.interior_z;
    const std::size_t local_cells =
        local_cells_representable ? local_tile.interior_z * plane : 0;
    local_shape =
        request.solvent.rism_bulk_susceptibility_local_z_begin ==
            local_tile.global_z_begin &&
        request.solvent.rism_bulk_susceptibility_local_z_extent ==
            local_tile.interior_z &&
        plane_representable && pair_count_representable &&
        local_cells_representable &&
        local_cells != 0 &&
        pairs <= std::numeric_limits<std::size_t>::max() / local_cells &&
        request.solvent.rism_bulk_susceptibility_local.size() ==
            pairs * local_cells;
  }
  int shape_status = local_shape ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &shape_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!shape_status)
    throw std::invalid_argument(
        "rank-local OZ susceptibility does not match the MPI z decomposition");
  if (local_response)
    validate_rank_local_reciprocity(request, n, rank, world, local_tile);
  const unsigned long long controls[14] = {
      n,
      request.solvent.rism_sites.size(),
      request.molecule.atoms.size(),
      electrostatic_source_count(request),
      request.max_iterations,
      static_cast<unsigned>(request.rism_closure),
      static_cast<unsigned>(request.derivatives),
      static_cast<unsigned>(request.rism_equation),
      static_cast<unsigned>(request.rism_iteration.acceleration),
      request.rism_iteration.acceleration == RismAcceleration::DIIS ? request.rism_iteration.history : 0,
      request.rism_iteration.acceleration == RismAcceleration::DIIS ? request.rism_iteration.warmup : 0,
      static_cast<unsigned>(request.rism_long_range_treatment),
      request.rism_apply_xvv_k0_correction ? 1ULL : 0ULL,
      local_response ? 1ULL : 0ULL};
  unsigned long long smallest[14]{}, largest[14]{};
  MPI_Allreduce(controls, smallest, 14, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(controls, largest, 14, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                MPI_COMM_WORLD);
  for (int i = 0; i < 14; ++i)
    if (smallest[i] != largest[i])
      throw std::invalid_argument(
          "OZ MPI ranks disagree on dimensions or iteration controls");
  const bool diis = request.rism_iteration.acceleration == RismAcceleration::DIIS;
  const double parameters[19] = {
      request.grid_spacing, request.solvent.temperature, request.rism_mixing,
      request.convergence_threshold, request.rism_minimum_distance,
      diis ? request.rism_iteration.regularization : 0.0,
      diis ? request.rism_iteration.coefficient_limit : 0.0,
      diis ? request.rism_iteration.restart_factor : 0.0,
      request.rism_grid_center.x, request.rism_grid_center.y, request.rism_grid_center.z,
      request.rism_charge_smearing, request.solvent.rism_inverse_debye_length,
      request.solvent.dielectric, request.solvent.rism_compressibility,
      request.solvent.rism_charge_smearing, request.solvent.ionic_strength};
  double minimum[19]{}, maximum[19]{};
  MPI_Allreduce(parameters, minimum, 19, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(parameters, maximum, 19, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  for (int i = 0; i < 19; ++i)
    if (minimum[i] != maximum[i])
      throw std::invalid_argument(
          "OZ MPI ranks disagree on physical or convergence settings");
  oz_collective_status(
      use_kokkos(request.parallel) && request.parallel.distributed_fft, true,
      "OZ MPI requires initialized Kokkos and distributed FFT on every rank");
  // A numerical-word fingerprint is independent of host byte order/padding.
  // Compare the input summary once with two scalar reductions.
  static_assert(sizeof(double) == sizeof(std::uint64_t) &&
                std::numeric_limits<double>::is_iec559);
  std::uint64_t fingerprint = UINT64_C(14695981039346656037);
  auto word = [&](std::uint64_t value) {
    fingerprint = (fingerprint ^ value) * UINT64_C(1099511628211);
  };
  auto scalar = [&](double value) {
    word(value == 0.0 ? 0 : std::bit_cast<std::uint64_t>(value));
  };
  word(!request.electrostatic_sources.empty() ? 2
       : !request.electron_density.empty()    ? 1
                                              : 0);
  for (const auto &atom : request.molecule.atoms) {
    word(static_cast<std::uint64_t>(atom.atomic_number));
    scalar(atom.charge);
    scalar(atom.position.x);
    scalar(atom.position.y);
    scalar(atom.position.z);
    scalar(atom.rism_lj_sigma);
    scalar(atom.rism_lj_epsilon);
  }
  for_each_electrostatic_source(request,
                                [&](const Vec3 &position, double charge) {
                                  scalar(position.x);
                                  scalar(position.y);
                                  scalar(position.z);
                                  scalar(charge);
                                });
  for (const auto &site : request.solvent.rism_sites) {
    scalar(site.charge);
    scalar(site.bulk_density);
    scalar(site.lj_sigma);
    scalar(site.lj_epsilon);
  }
  for (const auto &bond : request.molecule.bonds) {
    word(static_cast<std::uint64_t>(bond.first));
    word(static_cast<std::uint64_t>(bond.second));
    word(static_cast<std::uint64_t>(bond.order));
  }
  for (double value : request.solvent.rism_species_charges) scalar(value);
  for (double value : request.solvent.rism_background_correction) scalar(value);
  for (double value : request.solvent.rism_delhv0) scalar(value);
  for (double value : request.solvent.rism_delhv0_dt) scalar(value);
  if (!local_response)
    for (double value : request.solvent.rism_bulk_susceptibility)
      scalar(value);
  word(request.solvent.rism_radial_susceptibility.sample_count);
  scalar(request.solvent.rism_radial_susceptibility.wave_number_spacing);
  for (double value : request.solvent.rism_radial_susceptibility.values)
    scalar(value);
  std::uint64_t smallest_fingerprint = 0, largest_fingerprint = 0;
  MPI_Allreduce(&fingerprint, &smallest_fingerprint, 1, MPI_UINT64_T, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&fingerprint, &largest_fingerprint, 1, MPI_UINT64_T, MPI_MAX,
                MPI_COMM_WORLD);
  if (smallest_fingerprint != largest_fingerprint)
    throw std::invalid_argument(
        "OZ MPI ranks disagree on molecular, site or susceptibility data");
}
} // namespace

namespace {
class MpiOzWorkspace final : public OzCorrelationWorkspace {
  Exec execution_;
  std::size_t n_{0}, sites_{0}, plane_{0}, z_begin_{0}, z_extent_{0};
  std::unique_ptr<Comm> comm_;
  std::unique_ptr<SlabFFT> field_fft_;
  Fields product_, kernel_hat_;
  Kokkos::View<double ****, Kokkos::LayoutRight> radial_hat_;
  bool radial_response_{false};
  std::size_t response_bytes_{0};
  Kokkos::View<double *> c_, h_, update_;
  bool long_range_{false};
  bool long_range_reciprocal_{false};
  bool long_range_ionic_{false};
  bool long_range_real_space_{false};
  OzLongRangeSourceTable long_range_sources_;
  OzLongRangeSiteCharges long_range_site_charges_;
  // The OZ map needs the analytic c_lr spectrum in addition to the short
  // range closure.  Reciprocal ionic systems also retain h_lr so it can be
  // removed from the periodic response before adding the real-space field;
  // non-neutral real-space fallback does not retain that unused field.
  Fields long_range_direct_hat_, long_range_total_hat_;
  Kokkos::View<double *> long_range_direct_, long_range_total_;
  Kokkos::View<double *> xvv_k0_;
  std::unique_ptr<OzDevicePhysics> physics_;
  OzDeviceMixing mixer_;
  bool total_direct_restored_{false};

public:
  // Allocate this object collectively before entering any setup collective.
  void initialize(const SolvationRequest &request) {
    int world = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    n_ = std::max<std::size_t>(request.grid_points, 4);
    sites_ = request.solvent.rism_sites.size();
    plane_ = n_ * n_;
    const std::size_t n = n_, sites = sites_, plane = plane_,
                      pairs = sites * sites;
    agree_control(request, n, world);
    const bool direct = use_device_direct_mpi(request.parallel);
    const auto execution = execution_;
    auto &field_fft = field_fft_;
    auto &product = product_;
    auto &kernel_hat = kernel_hat_;
    auto &physics = physics_;
    auto &c = c_;
    auto &h = h_;
    auto &update = update_;
    bool valid = true;
    try {
      comm_ = std::make_unique<Comm>(MPI_COMM_WORLD, execution_);
      field_fft = std::make_unique<SlabFFT>(n, sites, world, direct);
      product = Fields("oz_mpi_response_hat",
                       KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(
                           field_fft->x_shape));
    } catch (...) {
      valid = false;
    }
    oz_collective_status(
        valid, true, "OZ field FFT workspace construction failed on a rank");
    z_begin_ = field_fft->z_start[2];
    z_extent_ = field_fft->z_shape[2];
    const std::size_t local_cells = z_extent_ * plane,
                      size = sites * local_cells;
    std::unique_ptr<SlabFFT> kernel_fft;
    valid = true;
    try {
      radial_response_ = has_radial_response(request.solvent);
      if (radial_response_) {
        auto shape = field_fft->x_shape;
        shape[3] = pairs;
        radial_hat_ = Kokkos::View<double ****, Kokkos::LayoutRight>(
            "oz_mpi_radial_chi_hat",
            KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(shape));
        fill_oz_radial_spectrum(request, radial_hat_, field_fft->x_start[0],
                                execution);
        response_bytes_ = oz_spectrum_bytes(radial_hat_.span(), sizeof(double));
      } else {
        kernel_fft = std::make_unique<SlabFFT>(n, pairs, world, direct);
        response_bytes_ =
            oz_spectrum_bytes(kernel_fft->x_frequency.span(), sizeof(Complex));
        auto host_kernel = Kokkos::create_mirror_view(kernel_fft->z_input);
        const bool local_response =
            !request.solvent.rism_bulk_susceptibility_local.empty();
        for (std::size_t pair = 0; pair < pairs; ++pair)
          for (std::size_t z = 0; z < z_extent_; ++z)
            for (std::size_t y = 0; y < n; ++y)
              for (std::size_t x = 0; x < n; ++x) {
                const std::size_t source_index =
                    local_response
                        ? pair * z_extent_ * plane + (z * n + y) * n + x
                        : pair * n * plane +
                              ((z_begin_ + z) * n + y) * n + x;
                const double value =
                    local_response
                        ? request.solvent.rism_bulk_susceptibility_local[source_index]
                        : request.solvent.rism_bulk_susceptibility[source_index];
                host_kernel(x, y, z, pair) = Complex(value, 0.0);
              }
        Kokkos::deep_copy(kernel_fft->z_input, host_kernel);
      }
      physics = std::make_unique<OzDevicePhysics>(request, z_begin_, z_extent_,
                                                  execution);
      c = Kokkos::View<double *>("oz_mpi_c", size);
      h = Kokkos::View<double *>("oz_mpi_h", size);
      update = Kokkos::View<double *>("oz_mpi_update", size);
      long_range_ = detail::oz_long_range_enabled(request);
      if (long_range_) {
        const auto metadata =
            detail::make_oz_long_range_metadata(request, n_);
        long_range_reciprocal_ =
            detail::oz_long_range_reciprocal_allowed(metadata);
        // Non-neutral ionic systems use the real-space fallback.  That path
        // responds to the complete direct correlation and therefore never
        // removes/reinserts h^(lr); avoid allocating an unused screened field.
        long_range_ionic_ =
            request.rism_long_range_treatment ==
                RismLongRangeTreatment::IonicSolvent &&
            long_range_reciprocal_;
        long_range_sources_ = OzLongRangeSourceTable(
            "oz_mpi_long_range_sources", metadata.sources.size(), 4);
        long_range_site_charges_ = OzLongRangeSiteCharges(
            "oz_mpi_long_range_site_charges", sites_);
        auto host_charges =
            Kokkos::create_mirror_view(long_range_site_charges_);
        for (std::size_t site = 0; site < sites_; ++site)
          host_charges(site) = request.solvent.rism_sites[site].charge;
        Kokkos::deep_copy(execution_, long_range_site_charges_, host_charges);
        long_range_direct_ =
            Kokkos::View<double *>("oz_mpi_long_range_direct", size);
        if (long_range_reciprocal_) {
          long_range_direct_hat_ = Fields(
              "oz_mpi_long_range_direct_hat",
              KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(
                  field_fft->x_shape));
          if (long_range_ionic_)
            long_range_total_hat_ = Fields(
                "oz_mpi_long_range_total_hat",
                KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(
                    field_fft->x_shape));
          if (long_range_ionic_)
            long_range_total_ =
                Kokkos::View<double *>("oz_mpi_long_range_total", size);
        }
      }
      const auto xvv_k0 = make_oz_xvv_k0_correction(request, n_);
      if (!xvv_k0.empty()) {
        xvv_k0_ = Kokkos::View<double *>("oz_mpi_xvv_k0", sites_);
        auto host_k0 = Kokkos::create_mirror_view(xvv_k0_);
        for (std::size_t site = 0; site < sites_; ++site)
          host_k0(site) = xvv_k0[site];
        Kokkos::deep_copy(execution, xvv_k0_, host_k0);
      }
      mixer_.initialize(request,size,true,execution_);
    } catch (...) {
      valid = false;
    }
    oz_collective_status(
        valid, true,
        "OZ local potential or susceptibility setup failed on a rank");
    if (kernel_fft) {
      kernel_fft->forward(*comm_);
      kernel_hat = kernel_fft->x_frequency;
      kernel_fft.reset();
    }
  }

  void update_long_range(const SolvationRequest &request) {
    if (!long_range_)
      return;
    OzLongRangeMetadata metadata;
    auto &fft = *field_fft_;
    bool valid = true;
    try {
      metadata = make_oz_long_range_metadata(request, n_);
      if (metadata.sources.size() != long_range_sources_.extent(0))
        throw std::invalid_argument(
            "OZ long-range source count changed within a workspace");
      auto host_sources = Kokkos::create_mirror_view(long_range_sources_);
      for (std::size_t source = 0; source < metadata.sources.size(); ++source) {
        host_sources(source, 0) = metadata.sources[source].x;
        host_sources(source, 1) = metadata.sources[source].y;
        host_sources(source, 2) = metadata.sources[source].z;
        host_sources(source, 3) = metadata.charges[source];
      }
      Kokkos::deep_copy(execution_, long_range_sources_, host_sources);
      if (oz_long_range_reciprocal_allowed(metadata) != long_range_reciprocal_)
        throw std::invalid_argument(
            "OZ long-range charge neutrality changed within a workspace");
      if (long_range_reciprocal_)
        fill_oz_long_range_spectrum_xslab(
            long_range_sources_, long_range_site_charges_, long_range_direct_hat_,
            metadata, request.grid_spacing, fft.x_start[0], false, execution_);
      else
        fill_oz_long_range_real_fields_zslab(
            long_range_sources_, long_range_site_charges_, long_range_direct_,
            long_range_total_, metadata, request.grid_spacing, z_begin_,
            z_extent_ * plane_, execution_);
      execution_.fence("OZ MPI long-range local preparation complete");
    } catch (...) {
      valid = false;
    }
    oz_collective_status(valid, true,
                         "OZ long-range local preparation failed on a rank");
    if (!long_range_reciprocal_) {
      long_range_real_space_ = true;
      return;
    }
    long_range_real_space_ = false;
    fft.inverse(long_range_direct_hat_, *comm_);
    const auto direct = long_range_direct_;
    const auto z_input = fft.z_input;
    const std::size_t n = n_, sites = sites_, local_cells = z_extent_ * plane_;
    valid = true;
    try {
      Kokkos::parallel_for(
          "oz_mpi_long_range_direct_real",
          Policy(execution_, 0, sites * local_cells),
          KOKKOS_LAMBDA(std::size_t index) {
            const std::size_t site = index / local_cells, k = index % local_cells;
            const std::size_t x = k % n, y = (k / n) % n, z = k / (n * n);
            direct(index) = z_input(x, y, z, site).real();
          });
      if (long_range_ionic_)
        fill_oz_long_range_spectrum_xslab(
            long_range_sources_, long_range_site_charges_, long_range_total_hat_,
            metadata, request.grid_spacing, fft.x_start[0], true, execution_);
      execution_.fence("OZ MPI long-range direct field and screened spectrum complete");
    } catch (...) {
      valid = false;
    }
    oz_collective_status(valid, true,
                         "OZ long-range field or screened spectrum failed on a rank");
    if (long_range_ionic_) {
      fft.inverse(long_range_total_hat_, *comm_);
      const auto total = long_range_total_;
      valid = true;
      try {
        Kokkos::parallel_for(
            "oz_mpi_long_range_total_real",
            Policy(execution_, 0, sites * local_cells),
            KOKKOS_LAMBDA(std::size_t index) {
              const std::size_t site = index / local_cells, k = index % local_cells;
              const std::size_t x = k % n, y = (k / n) % n, z = k / (n * n);
              total(index) = z_input(x, y, z, site).real();
            });
        execution_.fence("OZ MPI long-range screened field complete");
      } catch (...) {
        valid = false;
      }
      oz_collective_status(valid, true,
                           "OZ long-range screened field extraction failed on a rank");
    }
  }

  RismOzResponsePath response_path() const override {
    return RismOzResponsePath::DistributedFFT;
  }
  RismOzStageData snapshot() const override {
    RismOzStageData data;
    // The MPI workspace owns rank-local slab views in the execution space.
    // Export a fenced host snapshot for stage adapters; global assembly stays
    // outside this local boundary and remains the caller's responsibility.
    const std::size_t size = sites_ * z_extent_ * plane_;
    auto host_c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), c_);
    auto host_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), h_);
    data.direct_correlation.resize(size);
    data.total_correlation.resize(size);
    for (std::size_t i = 0; i < size; ++i) {
      data.direct_correlation[i] = host_c(i);
      data.total_correlation[i] = host_h(i);
    }
    data.iterations = result_.iterations;
    data.residual = result_.residual;
    return data;
  }

  void prepare(const SolvationRequest &request) override {
    result_ = {};
    result_.z_begin = z_begin_;
    result_.z_extent = z_extent_;
    result_.distributed = true;
    result_.response_spectrum_bytes = response_bytes_;
    total_direct_restored_ = false;
    bool valid = true;
    try {
      physics_->update_geometry(request);
      physics_->construct_potential();
      execution_.fence("OZ MPI potential phase complete");
    } catch (...) {
      valid = false;
    }
    oz_collective_status(
        valid, true, "OZ displaced potential construction failed on a rank");
    // Tail updates can enter FFT transpose collectives. Keep them outside the
    // purely local potential phase; update_long_range guards each local stage
    // before its next communication.
    update_long_range(request);
    // update_long_range selects the actual transport-safe tail construction.
    // In particular, the first non-neutral solve switches to real space.
    result_.long_range_path =
        !long_range_
            ? RismLongRangePath::Disabled
            : (long_range_real_space_ ? RismLongRangePath::RealSpaceAsymptotic
                                       : RismLongRangePath::ReciprocalFFT);
    const auto execution = execution_;
    const auto c = c_;
    const auto potential = physics_->potential();
    const auto long_range_direct = long_range_direct_;
    const bool has_long_range = long_range_;
    const std::size_t size = sites_ * z_extent_ * plane_;
    const double thermal = 8.617333262145e-5 * request.solvent.temperature;
    const bool hnc = request.rism_closure == RismClosure::HNC;
    valid = true;
    try {
      mixer_.reset();
      Kokkos::parallel_for(
          "oz_mpi_initialize_c", Policy(execution, 0, size),
          KOKKOS_LAMBDA(std::size_t i) {
            const double argument = -potential(i) / thermal;
            const double total =
                hnc || argument < 0.0 ? Kokkos::expm1(argument) : argument;
            c(i) = total - (has_long_range ? long_range_direct(i) : 0.0);
          });
      // h/update are produced by later stages; initialize them before any
      // host snapshot can be requested after Potential.
      Kokkos::deep_copy(execution, h_, 0.0);
      Kokkos::deep_copy(execution, update_, 0.0);
      execution.fence("OZ MPI initial direct correlation complete");
    } catch (...) {
      valid = false;
    }
    oz_collective_status(valid, true,
                         "OZ direct correlation initialization failed on a rank");
  }

  void response(const SolvationRequest &) override {
    const std::size_t n = n_, sites = sites_, plane = plane_,
                      local_cells = z_extent_ * plane,
                      size = sites * local_cells;
    const auto execution = execution_;
    const auto c = c_;
    const auto product = product_;
    const auto &field_fft = field_fft_;
    const auto &comm = *comm_;
    const auto long_range_direct = long_range_direct_;
    const bool has_long_range = long_range_;
    const bool has_ionic_long_range = long_range_ionic_;
    const bool has_long_range_real_space = long_range_real_space_;
    const Fields field = field_fft->z_input, field_hat = field_fft->x_frequency;
    // Packing and the local forward FFT retain the existing pre-transpose
    // guard. The product and local backward FFT likewise remain guarded
    // before the inverse transpose enters MPI.
    field_fft->forward(comm, [&] {
      Kokkos::parallel_for(
          "oz_mpi_pack_c", Policy(execution, 0, size),
          KOKKOS_LAMBDA(std::size_t i) {
            const std::size_t k = i % local_cells;
            field(k % n, (k / n) % n, k / plane, i / local_cells) =
                Complex(c(i) +
                            (has_long_range && has_long_range_real_space
                                 ? long_range_direct(i)
                                 : 0.0),
                        0.0);
          });
    });
    field_fft->inverse(product, comm, [&] {
      if (has_long_range && !has_long_range_real_space) {
        const auto direct_hat = long_range_direct_hat_;
        const std::size_t local_x = field_fft->x_shape[0];
        const std::size_t cells = local_x * n * n;
        Kokkos::parallel_for(
            "oz_mpi_add_long_range_direct_spectrum",
            Policy(execution, 0, cells * sites),
            KOKKOS_LAMBDA(std::size_t index) {
              const std::size_t site = index % sites;
              const std::size_t k = index / sites;
              field_hat(k / (n * n), (k / n) % n, k % n, site) +=
                  direct_hat(k / (n * n), (k / n) % n, k % n, site);
            });
      }
      if (radial_response_)
        apply_oz_response_spectrum(radial_hat_, field_hat, product, n, sites,
                                   execution);
      else
        apply_oz_response_spectrum(kernel_hat_, field_hat, product, n, sites,
                                   execution);
      if (has_ionic_long_range && !has_long_range_real_space) {
        const auto total_hat = long_range_total_hat_;
        const std::size_t local_x = field_fft->x_shape[0];
        const std::size_t cells = local_x * n * n;
        Kokkos::parallel_for(
            "oz_mpi_subtract_long_range_total_spectrum",
            Policy(execution, 0, cells * sites),
            KOKKOS_LAMBDA(std::size_t index) {
              const std::size_t site = index % sites;
              const std::size_t k = index / sites;
              product(k / (n * n), (k / n) % n, k % n, site) -=
                  total_hat(k / (n * n), (k / n) % n, k % n, site);
            });
      }
    });
    // SlabFFT::inverse fences its local completion before the final status
    // collective, so this stage returns with all resident output available.
  }

  void closure(const SolvationRequest &request) override {
    const std::size_t n = n_, sites = sites_, plane = plane_,
                      local_cells = z_extent_ * plane,
                      size = sites * local_cells;
    const auto execution = execution_;
    const auto c = c_, h = h_, update = update_;
    const auto potential = physics_->potential();
    const auto long_range_direct = long_range_direct_;
    const auto long_range_total = long_range_total_;
    const auto xvv_k0 = xvv_k0_;
    const bool has_long_range = long_range_;
    const bool has_ionic_long_range = long_range_ionic_;
    const bool has_long_range_real_space = long_range_real_space_;
    const double thermal = 8.617333262145e-5 * request.solvent.temperature;
    const bool hnc = request.rism_closure == RismClosure::HNC;
    const Fields field = field_fft_->z_input;
    double local_residual = 0.0;
    const double invalid = std::numeric_limits<double>::infinity();
    bool closure_valid = true;
    try {
      Kokkos::parallel_reduce(
          "oz_mpi_closure_defect", Policy(execution, 0, size),
          KOKKOS_LAMBDA(std::size_t i, double &maximum) {
            const std::size_t k = i % local_cells;
            h(i) = field(k % n, (k / n) % n, k / plane, i / local_cells).real();
            if (has_ionic_long_range && !has_long_range_real_space)
              h(i) += long_range_total(i);
            if (xvv_k0.extent(0) != 0)
              h(i) += xvv_k0(i / local_cells);
            const double total_c =
                c(i) + (has_long_range ? long_range_direct(i) : 0.0);
            const double indirect = h(i) - total_c;
            const double argument = -potential(i) / thermal + indirect;
            const double excess =
                hnc || argument < 0.0 ? Kokkos::expm1(argument) : argument;
            update(i) = excess - h(i);
            const double value =
                Kokkos::isfinite(update(i)) ? Kokkos::fabs(update(i)) : invalid;
            if (value > maximum)
              maximum = value;
          },
          Kokkos::Max<double>(local_residual));
      execution.fence("OZ before global defect reduction");
    } catch (...) {
      closure_valid = false;
    }
    closure_valid = closure_valid && std::isfinite(local_residual) &&
                    local_residual >= 0.0;
    // Share the defect reduction with its local status. Failed ranks send
    // zero rather than NaN/Inf so MPI_MAX has a defined numeric operand.
    std::array<double, 2> residual_packet{
        closure_valid ? local_residual : 0.0, closure_valid ? 0.0 : 1.0};
    MPI_Allreduce(MPI_IN_PLACE, residual_packet.data(), 2, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    if (residual_packet[1] != 0.0)
      throw std::runtime_error(
          "OZ local closure defect failed or correlation diverged on a rank");
    result_.residual = residual_packet[0];
  }

  void mix(const SolvationRequest &request) override {
    if (request.rism_iteration.acceleration == RismAcceleration::DIIS) {
      // DIIS performs its own guarded Gram/candidate collectives. Do not
      // enclose the entire operation in a local-only preparation guard.
      mixer_.step(c_, update_, result_.residual);
    } else {
      bool valid = true;
      try {
        mixer_.step(c_, update_, result_.residual);
        execution_.fence("OZ MPI linear mixing phase complete");
      } catch (...) {
        valid = false;
      }
      oz_collective_status(valid, true,
                           "OZ local linear mixing failed on a rank");
    }
    mixer_.diagnostics(result_);
  }

  OzCorrelations finalize(const SolvationRequest &request,
                          bool export_fields) override {
    if (result_.residual > request.convergence_threshold)
      return std::move(result_);
    const std::size_t size = sites_ * z_extent_ * plane_;
    const auto execution = execution_;
    const auto c = c_, h = h_;
    const auto long_range_direct = long_range_direct_;
    bool valid = true;
    try {
      if (long_range_ && !total_direct_restored_) {
        Kokkos::parallel_for(
            "oz_mpi_export_total_direct", Policy(execution, 0, size),
            KOKKOS_LAMBDA(std::size_t i) { c(i) += long_range_direct(i); });
        execution.fence("OZ MPI long-range direct correlation restored");
        total_direct_restored_ = true;
      }
      physics_->finish(c, h, xvv_k0_, result_, export_fields);
      execution.fence("OZ MPI final thermodynamics and force complete");
    } catch (...) {
      valid = false;
    }
    oz_collective_status(
        valid, true,
        "OZ local device thermodynamics or force failed on a rank");
    if (export_fields)
      result_.reaction_potential = physics_->reaction_potential(request, true);
    if (!export_fields)
      return std::move(result_);
    valid = true;
    try {
      auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), c);
      auto hh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), h);
      result_.c.resize(size);
      result_.h.resize(size);
      for (std::size_t i = 0; i < size; ++i) {
        result_.c[i] = hc(i);
        result_.h[i] = hh(i);
      }
      execution.fence("OZ MPI correlation export phase complete");
    } catch (...) {
      valid = false;
    }
    oz_collective_status(valid, true,
                         "OZ local correlation export failed on a rank");
    return std::move(result_);
  }
};
} // namespace

void agree_oz_request_before_validation(const SolvationRequest &request) {
  agree_oz_mpi_compilation();
  agree_oz_request_before_validation_impl(request);
}

std::unique_ptr<OzCorrelationWorkspace>
make_mpi_oz_workspace(const SolvationRequest &request) {
  if (!mpi_runtime_initialized())
    throw std::runtime_error("OZ MPI requires active MPI_Init");
  std::unique_ptr<MpiOzWorkspace> workspace;
  bool allocated = true;
  try {
    workspace = std::make_unique<MpiOzWorkspace>();
  } catch (const std::exception &) {
    allocated = false;
  }
  oz_collective_status(allocated, true,
                       "OZ MPI workspace allocation failed on a rank");
  workspace->initialize(request);
  return workspace;
}

} // namespace libsolvent::detail
#else
namespace libsolvent::detail {
void agree_oz_request_before_validation(const SolvationRequest &) {
  agree_oz_mpi_compilation();
}

std::unique_ptr<OzCorrelationWorkspace>
make_mpi_oz_workspace(const SolvationRequest &) {
  throw std::runtime_error(
      "OZ MPI requires MPI and the distributed Kokkos-FFT build");
}
} // namespace libsolvent::detail
#endif
