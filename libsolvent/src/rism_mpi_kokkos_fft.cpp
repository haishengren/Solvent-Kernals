#include "libsolvent/rism.hpp"
#include "libsolvent/parallel.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#if defined(LIBSOLVENT_HAS_MPI) && defined(LIBSOLVENT_HAS_KOKKOS) && \
    defined(LIBSOLVENT_HAS_KOKKOS_FFT_DISTRIBUTED)
#include <Kokkos_Core.hpp>
#include "rism_kokkos_policy.hpp"
#include "rism_fft_mpi_transport.hpp"
#include <KokkosFFT.hpp>
#include "KokkosFFT_Distributed_All2All.hpp"
#include "KokkosFFT_Distributed_MPI_Comm.hpp"
#include "KokkosFFT_Distributed_MPI_Extents.hpp"
#include "KokkosFFT_Distributed_PackUnpack.hpp"
#include "KokkosFFT_Distributed_TransBlock.hpp"
#include "KokkosFFT_Distributed_Extents.hpp"
#include <mpi.h>

namespace libsolvent {
namespace {

using ExecutionSpace = Kokkos::DefaultExecutionSpace;
using Complex = Kokkos::complex<double>;
using View3D = Kokkos::View<Complex***, Kokkos::LayoutRight, ExecutionSpace>;
using HostView4D = Kokkos::View<Complex****, Kokkos::LayoutRight, Kokkos::HostSpace>;
using DeviceView4D = Kokkos::View<Complex****, Kokkos::LayoutRight, ExecutionSpace>;
using HostView5D = Kokkos::View<Complex*****, Kokkos::LayoutRight, Kokkos::HostSpace>;
using DeviceView5D = Kokkos::View<Complex*****, Kokkos::LayoutRight, ExecutionSpace>;
using Extents3D = std::array<std::size_t, 3>;
using Map3D = std::array<std::size_t, 3>;
using Extents4D = std::array<std::size_t, 4>;
using Extents5D = std::array<std::size_t, 5>;
using Map4D = std::array<std::size_t, 4>;

template <std::size_t Rank>
void validate_mpi_buffer_extents(const std::array<std::size_t, Rank>& extents,
                                 int world) {
  std::size_t elements = 1;
  for (const auto extent : extents) {
    if (extent != 0 && elements > std::numeric_limits<std::size_t>::max() / extent)
      throw std::overflow_error("distributed RISM FFT transpose buffer size overflow");
    elements *= extent;
  }
  if (world > 0) {
    const std::size_t process_count = static_cast<std::size_t>(world);
    const std::size_t max_elements_per_rank =
        elements / process_count + (elements % process_count != 0 ? 1 : 0);
    if (max_elements_per_rank >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument(
          "distributed RISM FFT transpose exceeds MPI int count limit");
    }
  }
}

struct DistributedTransposeWorkspace {
  DeviceView4D send;
  DeviceView4D receive;
  HostView4D host_send;
  HostView4D host_receive;
  bool device_direct{false};
};

DistributedTransposeWorkspace make_transpose_workspace(
    const std::array<std::size_t, 4>& extents, bool device_direct) {
  DistributedTransposeWorkspace workspace;
  workspace.send = DeviceView4D(
      "rism_fft_transpose_send",
      KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(extents));
  workspace.receive = DeviceView4D(
      "rism_fft_transpose_receive",
      KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(extents));
  if (!device_direct) {
    workspace.host_send = HostView4D(
        "rism_fft_transpose_host_send",
        KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(extents));
    workspace.host_receive = HostView4D(
        "rism_fft_transpose_host_receive",
        KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(extents));
  }
  workspace.device_direct = device_direct;
  return workspace;
}

struct DistributedTransposeWorkspace4D {
  DeviceView5D send;
  DeviceView5D receive;
  HostView5D host_send;
  HostView5D host_receive;
  bool device_direct{false};
};

DistributedTransposeWorkspace4D make_transpose_workspace4d(
    const std::array<std::size_t, 5>& extents, bool device_direct) {
  DistributedTransposeWorkspace4D workspace;
  workspace.send = DeviceView5D(
      "rism_fft_transpose4d_send",
      KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(extents));
  workspace.receive = DeviceView5D(
      "rism_fft_transpose4d_receive",
      KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(extents));
  if (!device_direct) {
    workspace.host_send = HostView5D(
        "rism_fft_transpose4d_host_send",
        KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(extents));
    workspace.host_receive = HostView5D(
        "rism_fft_transpose4d_host_receive",
        KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(extents));
  }
  workspace.device_direct = device_direct;
  return workspace;
}

template <typename InView, typename OutView>
void transpose_z_x(const InView& input, const OutView& output,
                   const std::array<std::size_t, 4>& buffer_extents,
                   DistributedTransposeWorkspace& workspace,
                   const ExecutionSpace& execution_space,
                   const KokkosFFT::Distributed::Impl::ScopedMPIComm<ExecutionSpace>& comm,
                   const KokkosFFT::Direction direction) {
  static constexpr Map3D map012{0, 1, 2};
  // The source topology is z-slab and the destination topology is x-slab.
  // Axis 0 is the full dimension merged into the source slab, while axis 2
  // is the full dimension merged into the destination slab.
  static constexpr std::size_t source_axis = 0;
  static constexpr std::size_t destination_axis = 2;
  (void)buffer_extents;

  // Host staging is needed when MPI cannot access device memory directly.
  // The pack/unpack kernels still run on the selected execution space, and
  // the only host synchronization is at the communication boundary.
  const bool forward = direction == KokkosFFT::Direction::forward;
  const std::size_t pack_axis = forward ? source_axis : destination_axis;
  const std::size_t unpack_axis = forward ? destination_axis : source_axis;
  KokkosFFT::Distributed::Impl::pack(execution_space, input, workspace.send,
                                      map012, pack_axis);
  execution_space.fence();
  if (workspace.device_direct)
    detail::rism_fft_alltoall(workspace.send, workspace.receive, comm.comm(), comm.size());
  else {
    Kokkos::deep_copy(workspace.host_send, workspace.send);
    detail::rism_fft_alltoall(workspace.host_send, workspace.host_receive, comm.comm(), comm.size());
    Kokkos::deep_copy(workspace.receive, workspace.host_receive);
  }
  execution_space.fence();
  KokkosFFT::Distributed::Impl::unpack(execution_space, workspace.receive,
                                        output, map012, unpack_axis);
}

template <typename InView, typename OutView>
void transpose_z_x_4d(const InView& input, const OutView& output,
                      const std::array<std::size_t, 5>& buffer_extents,
                      DistributedTransposeWorkspace4D& workspace,
                      const ExecutionSpace& execution_space,
                      const KokkosFFT::Distributed::Impl::ScopedMPIComm<ExecutionSpace>& comm,
                      const KokkosFFT::Direction direction) {
  static constexpr Map4D map0123{0, 1, 2, 3};
  static constexpr std::size_t source_axis = 0;
  static constexpr std::size_t destination_axis = 2;
  (void)buffer_extents;
  const bool forward = direction == KokkosFFT::Direction::forward;
  const std::size_t pack_axis = forward ? source_axis : destination_axis;
  const std::size_t unpack_axis = forward ? destination_axis : source_axis;
  KokkosFFT::Distributed::Impl::pack(execution_space, input, workspace.send,
                                      map0123, pack_axis);
  execution_space.fence();
  if (workspace.device_direct)
    detail::rism_fft_alltoall(workspace.send, workspace.receive, comm.comm(), comm.size());
  else {
    Kokkos::deep_copy(workspace.host_send, workspace.send);
    detail::rism_fft_alltoall(workspace.host_send, workspace.host_receive, comm.comm(), comm.size());
    Kokkos::deep_copy(workspace.receive, workspace.host_receive);
  }
  execution_space.fence();
  KokkosFFT::Distributed::Impl::unpack(execution_space, workspace.receive,
                                        output, map0123, unpack_axis);
}

struct SiteSolve {
  double energy{0.0};
  std::vector<double> density;
  std::size_t iterations{0};
  double residual{0.0};
  bool converged{false};
  std::size_t global_z_begin{0};
  std::size_t local_z_extent{0};
};

SiteSolve solve_distributed_fft_site(const SolvationRequest& request,
                                     std::size_t site_index) {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized)
    throw std::runtime_error("distributed RISM FFT requires MPI_Init before solve()");

  int rank = 0;
  int world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  (void)rank;
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  if (static_cast<std::size_t>(world) > n)
    throw std::invalid_argument("distributed RISM FFT requires grid_points >= MPI world size");

  const Extents3D global_extents{n, n, n};
  const Extents3D z_topology{1, 1, static_cast<std::size_t>(world)};
  const Extents3D x_topology{static_cast<std::size_t>(world), 1, 1};
  const KokkosFFT::Distributed::Topology<std::size_t, 3> z_distribution(z_topology);
  const KokkosFFT::Distributed::Topology<std::size_t, 3> x_distribution(x_topology);
  const auto [z_extents, z_starts] =
      KokkosFFT::Distributed::compute_local_extents_and_starts(
          global_extents, z_distribution, MPI_COMM_WORLD);
  const auto [x_extents, x_starts] =
      KokkosFFT::Distributed::compute_local_extents_and_starts(
          global_extents, x_distribution, MPI_COMM_WORLD);
  (void)x_starts;
  const auto buffer_extents =
      KokkosFFT::Distributed::Impl::compute_buffer_extents<Kokkos::LayoutRight>(
          global_extents, z_topology, x_topology);
  validate_mpi_buffer_extents(buffer_extents, world);

  const double h = std::max(request.grid_spacing, 1e-3);
  const double bulk = std::max(request.solvent.rism_sites[site_index].bulk_density,
                               1e-12);
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const double correlation_length = std::max(
      request.solvent.rism_sites[site_index].correlation_length, h);
  const double correlation_weight =
      std::exp(-(h * h) / (2.0 * correlation_length * correlation_length)) / 6.0;
  const double center = 0.5 * static_cast<double>(n - 1) * h;
  const double site_charge = request.solvent.rism_sites[site_index].charge;
  const bool custom_kernel = has_rism_convolution_kernel(request.solvent);
  const bool hnc_closure = request.rism_closure == RismClosure::HNC;

  ExecutionSpace execution_space;
  View3D density;
  View3D next;
  Kokkos::View<double*> atom_x;
  Kokkos::View<double*> atom_y;
  Kokkos::View<double*> atom_z;
  Kokkos::View<double*> atom_q;
  View3D field_z;
  View3D field_xy_hat;
  View3D field_x_hat;
  View3D field_xyz_hat;
  View3D convolution_x_hat;
  View3D convolution_x;
  View3D convolution_xy_hat;
  View3D convolution_z;
  View3D kernel_z;
  View3D kernel_xy_hat;
  View3D kernel_x_hat;
  View3D kernel_xyz_hat;
  using RealHostView = Kokkos::View<double*, Kokkos::HostSpace>;
  RealHostView host_x;
  RealHostView host_y;
  RealHostView host_z;
  RealHostView host_q;
  bool allocation_local = true;
  try {
    density = View3D("distributed_rism_density", z_extents[0], z_extents[1],
                     z_extents[2]);
    next = View3D("distributed_rism_density_next", z_extents[0], z_extents[1],
                  z_extents[2]);
    Kokkos::deep_copy(density, Complex(bulk, 0.0));
    Kokkos::deep_copy(next, Complex(bulk, 0.0));

    const std::size_t nsource = electrostatic_source_count(request);
    atom_x = Kokkos::View<double*>("distributed_rism_atom_x", nsource);
    atom_y = Kokkos::View<double*>("distributed_rism_atom_y", nsource);
    atom_z = Kokkos::View<double*>("distributed_rism_atom_z", nsource);
    atom_q = Kokkos::View<double*>("distributed_rism_atom_q", nsource);
    host_x = Kokkos::create_mirror_view(atom_x);
    host_y = Kokkos::create_mirror_view(atom_y);
    host_z = Kokkos::create_mirror_view(atom_z);
    host_q = Kokkos::create_mirror_view(atom_q);
    std::size_t source_index = 0;
    for_each_electrostatic_source(
        request, [&](const Vec3& position, double charge) {
          host_x(source_index) = position.x;
          host_y(source_index) = position.y;
          host_z(source_index) = position.z;
          host_q(source_index) = charge;
          ++source_index;
        });
    Kokkos::deep_copy(atom_x, host_x);
    Kokkos::deep_copy(atom_y, host_y);
    Kokkos::deep_copy(atom_z, host_z);
    Kokkos::deep_copy(atom_q, host_q);

    field_z = View3D("distributed_rism_field_z", z_extents[0], z_extents[1],
                     z_extents[2]);
    field_xy_hat = View3D("distributed_rism_field_xy_hat", z_extents[0],
                          z_extents[1], z_extents[2]);
    field_x_hat = View3D("distributed_rism_field_x_hat", x_extents[0],
                         x_extents[1], x_extents[2]);
    field_xyz_hat = View3D("distributed_rism_field_xyz_hat", x_extents[0],
                           x_extents[1], x_extents[2]);
    convolution_x_hat = View3D("distributed_rism_convolution_x_hat",
                               x_extents[0], x_extents[1], x_extents[2]);
    convolution_x = View3D("distributed_rism_convolution_x", x_extents[0],
                           x_extents[1], x_extents[2]);
    convolution_xy_hat = View3D("distributed_rism_convolution_xy_hat",
                                z_extents[0], z_extents[1], z_extents[2]);
    convolution_z = View3D("distributed_rism_convolution_z", z_extents[0],
                           z_extents[1], z_extents[2]);
    kernel_z = View3D("distributed_rism_kernel_z", z_extents[0], z_extents[1],
                      z_extents[2]);
    kernel_xy_hat = View3D("distributed_rism_kernel_xy_hat", z_extents[0],
                           z_extents[1], z_extents[2]);
    kernel_x_hat = View3D("distributed_rism_kernel_x_hat", x_extents[0],
                          x_extents[1], x_extents[2]);
    kernel_xyz_hat = View3D("distributed_rism_kernel_xyz_hat", x_extents[0],
                            x_extents[1], x_extents[2]);
  } catch (...) {
    allocation_local = false;
  }
  int allocation_status = allocation_local ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &allocation_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!allocation_status)
    throw std::runtime_error(
        "distributed RISM FFT device or host workspace allocation failed on a rank");
  using KernelPolicy =
      Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::size_t>>;
  const std::size_t tile = detail::rism_tile_edge<3>(request.parallel.tile_size);
  KernelPolicy kernel_policy(
      {0, 0, 0}, {z_extents[0], z_extents[1], z_extents[2]},
      {tile, tile, tile});
  using Axes2D = KokkosFFT::axis_type<2>;
  using Axis1D = KokkosFFT::axis_type<1>;
  using Plan2D = KokkosFFT::Plan<ExecutionSpace, View3D, View3D, 2>;
  using Plan1D = KokkosFFT::Plan<ExecutionSpace, View3D, View3D, 1>;
  std::unique_ptr<Plan2D> xy_forward;
  std::unique_ptr<Plan2D> xy_backward;
  std::unique_ptr<Plan1D> z_forward;
  std::unique_ptr<Plan1D> z_backward;
  std::unique_ptr<Plan2D> kernel_xy_forward;
  std::unique_ptr<Plan1D> kernel_z_forward;
  std::unique_ptr<DistributedTransposeWorkspace> workspace;
  using ScopedComm = KokkosFFT::Distributed::Impl::ScopedMPIComm<ExecutionSpace>;
  std::unique_ptr<ScopedComm> comm;
  bool setup_local = true;
  try {
    if (custom_kernel) {
      auto host_kernel = Kokkos::create_mirror_view(kernel_z);
      for (std::size_t z = 0; z < z_extents[2]; ++z) {
        const std::size_t global_z = z_starts[2] + z;
        for (std::size_t y = 0; y < n; ++y)
          for (std::size_t x = 0; x < n; ++x)
            host_kernel(x, y, z) = Complex(
                request.solvent.rism_convolution_kernel[(global_z * n + y) * n + x],
                0.0);
      }
      Kokkos::deep_copy(kernel_z, host_kernel);
    } else {
      Kokkos::parallel_for(
          "libsolvent::distributed_rism_kernel", kernel_policy,
          KOKKOS_LAMBDA(const std::size_t x, const std::size_t y,
                        const std::size_t z) {
            const std::size_t global_z = z_starts[2] + z;
            double value = 0.0;
            if (y == 0 && global_z == 0 && (x == 1 || x == n - 1)) value = 1.0 / 6.0;
            if (x == 0 && global_z == 0 && (y == 1 || y == n - 1)) value = 1.0 / 6.0;
            if (x == 0 && y == 0 && (global_z == 1 || global_z == n - 1)) value = 1.0 / 6.0;
            kernel_z(x, y, z) = Complex(value, 0.0);
          });
    }
    execution_space.fence();
    xy_forward = std::make_unique<Plan2D>(
        execution_space, field_z, field_xy_hat,
        KokkosFFT::Direction::forward, Axes2D{0, 1});
    xy_backward = std::make_unique<Plan2D>(
        execution_space, convolution_xy_hat, convolution_z,
        KokkosFFT::Direction::backward, Axes2D{0, 1});
    z_forward = std::make_unique<Plan1D>(
        execution_space, field_x_hat, field_xyz_hat,
        KokkosFFT::Direction::forward, Axis1D{2});
    z_backward = std::make_unique<Plan1D>(
        execution_space, convolution_x_hat, convolution_x,
        KokkosFFT::Direction::backward, Axis1D{2});
    kernel_xy_forward = std::make_unique<Plan2D>(
        execution_space, kernel_z, kernel_xy_hat,
        KokkosFFT::Direction::forward, Axes2D{0, 1});
    kernel_z_forward = std::make_unique<Plan1D>(
        execution_space, kernel_x_hat, kernel_xyz_hat,
        KokkosFFT::Direction::forward, Axis1D{2});
    const bool device_direct = use_device_direct_mpi(request.parallel);
    workspace = std::make_unique<DistributedTransposeWorkspace>(
        make_transpose_workspace(buffer_extents, device_direct));
    comm = std::make_unique<ScopedComm>(MPI_COMM_WORLD, execution_space);
  } catch (...) {
    setup_local = false;
  }
  int setup_status = setup_local ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &setup_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!setup_status)
    throw std::runtime_error(
        "distributed RISM FFT plan or transpose workspace setup failed on a rank");
  kernel_xy_forward->execute_impl(kernel_z, kernel_xy_hat);
  transpose_z_x(kernel_xy_hat, kernel_x_hat, buffer_extents, *workspace,
                execution_space, *comm, KokkosFFT::Direction::forward);
  kernel_z_forward->execute_impl(kernel_x_hat, kernel_xyz_hat);

  double residual = 0.0;
  std::size_t iterations = 0;
  KernelPolicy grid_policy(
      {0, 0, 0}, {z_extents[0], z_extents[1], z_extents[2]},
      {tile, tile, tile});
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
    Kokkos::parallel_for(
        "libsolvent::distributed_rism_pack", grid_policy,
        KOKKOS_LAMBDA(const std::size_t x, const std::size_t y,
                      const std::size_t z) {
          field_z(x, y, z) = density(x, y, z) - Complex(bulk, 0.0);
        });
    xy_forward->execute_impl(field_z, field_xy_hat);
    transpose_z_x(field_xy_hat, field_x_hat, buffer_extents, *workspace,
                  execution_space, *comm, KokkosFFT::Direction::forward);
    z_forward->execute_impl(field_x_hat, field_xyz_hat);
    Kokkos::parallel_for(
        "libsolvent::distributed_rism_frequency_product",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::size_t>>(
            {0, 0, 0}, {x_extents[0], x_extents[1], x_extents[2]},
            {tile, tile, tile}),
        KOKKOS_LAMBDA(const std::size_t x, const std::size_t y,
                      const std::size_t z) {
          convolution_x_hat(x, y, z) = field_xyz_hat(x, y, z) * kernel_xyz_hat(x, y, z);
        });
    z_backward->execute_impl(convolution_x_hat, convolution_x);
    transpose_z_x(convolution_x, convolution_xy_hat, buffer_extents, *workspace,
                  execution_space, *comm, KokkosFFT::Direction::backward);
    xy_backward->execute_impl(convolution_xy_hat, convolution_z);

    Kokkos::parallel_for(
        "libsolvent::distributed_rism_update", grid_policy,
        KOKKOS_LAMBDA(const std::size_t x, const std::size_t y,
                      const std::size_t z) {
          const std::size_t global_z = z_starts[2] + z;
          const Vec3 point{static_cast<double>(x) * h - center,
                           static_cast<double>(y) * h - center,
                           static_cast<double>(global_z) * h - center};
          double potential = 0.0;
          for (std::size_t atom = 0; atom < atom_x.extent(0); ++atom) {
            const double dx = point.x - atom_x(atom);
            const double dy = point.y - atom_y(atom);
            const double dz = point.z - atom_z(atom);
            const double radius = Kokkos::sqrt(dx * dx + dy * dy + dz * dz + 1e-16);
            potential += atom_q(atom) / (radius > 0.5 * h ? radius : 0.5 * h);
          }
          const double neighbour_excess = convolution_z(x, y, z).real() / bulk;
          const double site_potential = site_charge * potential;
          const double correlation_term = custom_kernel
              ? neighbour_excess
              : (6.0 * correlation_weight) * neighbour_excess;
          const double argument = -request.rism_reference_electrostatic_scale * site_potential * site_potential +
                                  correlation_term;
          const double bounded = argument < -50.0 ? -50.0 : (argument > 50.0 ? 50.0 : argument);
          const double ratio = hnc_closure
                                   ? Kokkos::exp(bounded)
                                   : (bounded < 0.0 ? Kokkos::exp(bounded) : 1.0 + bounded);
          const double target = bulk * (ratio > 0.0 ? ratio : 0.0);
          next(x, y, z) = (1.0 - mixing) * density(x, y, z) + mixing * target;
        });
    double local_residual = 0.0;
    Kokkos::parallel_reduce(
        "libsolvent::distributed_rism_residual", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, z_extents[0] * z_extents[1] * z_extents[2]),
        KOKKOS_LAMBDA(const std::size_t linear, double& value) {
          const std::size_t z = linear / (z_extents[0] * z_extents[1]);
          const std::size_t y = (linear / z_extents[0]) % z_extents[1];
          const std::size_t x = linear % z_extents[0];
          value = Kokkos::max(value, Kokkos::abs(next(x, y, z).real() - density(x, y, z).real()));
        },
        Kokkos::Max<double>(local_residual));
    std::swap(density, next);
    // The reduction result is passed to an MPI collective on the host.  Keep
    // this fence explicit for asynchronous GPU execution spaces.
    execution_space.fence();
    MPI_Allreduce(&local_residual, &residual, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    iterations = iter + 1;
    if (residual < request.convergence_threshold) break;
  }

  double local_energy = 0.0;
  Kokkos::parallel_reduce(
      "libsolvent::distributed_rism_energy",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, z_extents[0] * z_extents[1] * z_extents[2]),
      KOKKOS_LAMBDA(const std::size_t linear, double& value) {
        const std::size_t z = linear / (z_extents[0] * z_extents[1]);
        const std::size_t y = (linear / z_extents[0]) % z_extents[1];
        const std::size_t x = linear % z_extents[0];
        value += 0.5 * (density(x, y, z).real() - bulk) * h * h * h;
      },
      local_energy);
  execution_space.fence();
  double energy = 0.0;
  MPI_Allreduce(&local_energy, &energy, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);

  Kokkos::fence();
  decltype(Kokkos::create_mirror_view(density)) host_density;
  bool host_export_local = true;
  try {
    host_density = Kokkos::create_mirror_view(density);
    Kokkos::deep_copy(host_density, density);
  } catch (...) {
    host_export_local = false;
  }
  int host_export_status = host_export_local ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &host_export_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!host_export_status)
    throw std::runtime_error(
        "distributed RISM FFT host density mirror allocation failed on a rank");
  const std::size_t plane = n * n;
  const std::size_t maximum = std::vector<double>().max_size();
  const bool output_representable = z_extents[2] == 0 ||
      plane <= maximum / z_extents[2];
  const std::size_t output_size = output_representable
      ? z_extents[2] * plane : 0;
  int output_layout_status = output_representable && output_size <= maximum ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &output_layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!output_layout_status)
    throw std::length_error(
        "distributed RISM FFT density export exceeds the addressable range");
  std::vector<double> result;
  bool output_allocated = true;
  try { result.resize(output_size); }
  catch (...) { output_allocated = false; }
  int output_status = output_allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &output_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!output_status)
    throw std::runtime_error(
        "distributed RISM FFT density export allocation failed on a rank");
  for (std::size_t z = 0; z < z_extents[2]; ++z)
    for (std::size_t y = 0; y < n; ++y)
      for (std::size_t x = 0; x < n; ++x)
        result[(z * n + y) * n + x] = host_density(x, y, z).real();
  return {energy, std::move(result), iterations, residual,
          residual < request.convergence_threshold, z_starts[2], z_extents[2]};
}

// Multi-site channels share the same pencil transposes and FFT plans. The
// site index is the innermost batch dimension so one communication phase
// redistributes every solvent site together. Pair kernels reuse that layout by
// flattening the target/source pair into a second batched transform.
SolvationResult solve_distributed_fft_multisite(const SolvationRequest& input) {
  SolvationRequest request = input;
  if (request.solvent.rism_sites.empty()) {
    request.solvent.rism_sites = {{"default", 0.0, request.rism_bulk_density,
                                   request.rism_correlation_length}};
  }
  const std::size_t site_count = request.solvent.rism_sites.size();
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized)
    throw std::runtime_error("distributed RISM FFT requires MPI_Init before solve()");
  int rank = 0;
  int world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  (void)rank;
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  if (static_cast<std::size_t>(world) > n)
    throw std::invalid_argument("distributed RISM FFT requires grid_points >= MPI world size");
  const bool custom_pair_kernels = has_rism_site_convolution_kernels(request.solvent);
  const std::size_t pair_count = site_count * site_count;

  const Extents3D global3{n, n, n};
  const Extents3D z_topology3{1, 1, static_cast<std::size_t>(world)};
  const KokkosFFT::Distributed::Topology<std::size_t, 3> z_distribution(z_topology3);
  const auto [z_extents3, z_starts3] =
      KokkosFFT::Distributed::compute_local_extents_and_starts(
          global3, z_distribution, MPI_COMM_WORLD);
  const Extents4D global4{n, n, n, site_count};
  const Extents4D z_topology4{1, 1, static_cast<std::size_t>(world), 1};
  const Extents4D x_topology4{static_cast<std::size_t>(world), 1, 1, 1};
  const KokkosFFT::Distributed::Topology<std::size_t, 4> z_distribution4(z_topology4);
  const KokkosFFT::Distributed::Topology<std::size_t, 4> x_distribution4(x_topology4);
  const auto buffer_extents =
      KokkosFFT::Distributed::Impl::compute_buffer_extents<Kokkos::LayoutRight>(
          global4, z_topology4, x_topology4);
  validate_mpi_buffer_extents(buffer_extents, world);
  const auto [z_extents4, z_starts4] =
      KokkosFFT::Distributed::compute_local_extents_and_starts(
          global4, z_distribution4, MPI_COMM_WORLD);
  const auto [x_extents4, x_starts4] =
      KokkosFFT::Distributed::compute_local_extents_and_starts(
          global4, x_distribution4, MPI_COMM_WORLD);
  (void)z_starts4;
  (void)x_starts4;
  Extents5D pair_buffer_extents{};
  Extents4D pair_z_extents4{};
  Extents4D pair_x_extents4{};
  if (custom_pair_kernels) {
    const Extents4D pair_global4{n, n, n, pair_count};
    const Extents4D pair_z_topology4{1, 1, static_cast<std::size_t>(world), 1};
    const Extents4D pair_x_topology4{static_cast<std::size_t>(world), 1, 1, 1};
    pair_buffer_extents =
        KokkosFFT::Distributed::Impl::compute_buffer_extents<Kokkos::LayoutRight>(
            pair_global4, pair_z_topology4, pair_x_topology4);
    validate_mpi_buffer_extents(pair_buffer_extents, world);
    const auto pair_z_result =
        KokkosFFT::Distributed::compute_local_extents_and_starts(
            pair_global4,
            KokkosFFT::Distributed::Topology<std::size_t, 4>(pair_z_topology4),
            MPI_COMM_WORLD);
    const auto pair_x_result =
        KokkosFFT::Distributed::compute_local_extents_and_starts(
            pair_global4,
            KokkosFFT::Distributed::Topology<std::size_t, 4>(pair_x_topology4),
            MPI_COMM_WORLD);
    pair_z_extents4 = std::get<0>(pair_z_result);
    pair_x_extents4 = std::get<0>(pair_x_result);
  }

  const double h = std::max(request.grid_spacing, 1e-3);
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const double center = 0.5 * static_cast<double>(n - 1) * h;
  const bool hnc_closure = request.rism_closure == RismClosure::HNC;
  using View4D = Kokkos::View<Complex****, Kokkos::LayoutRight, ExecutionSpace>;
  ExecutionSpace execution_space;
  const bool coupled = has_rism_direct_correlation(request.solvent);
  View4D density;
  View4D next;
  Kokkos::View<double*> site_charge;
  Kokkos::View<double*> site_bulk;
  Kokkos::View<double*> site_weight;
  Kokkos::View<double*> direct_correlation;
  Kokkos::View<double*> atom_x;
  Kokkos::View<double*> atom_y;
  Kokkos::View<double*> atom_z;
  Kokkos::View<double*> atom_q;
  const std::size_t nsource = electrostatic_source_count(request);
  bool allocation_local = true;
  try {
    density = View4D("distributed_rism_batch_density", z_extents4[0],
                     z_extents4[1], z_extents4[2], site_count);
    next = View4D("distributed_rism_batch_next", z_extents4[0], z_extents4[1],
                  z_extents4[2], site_count);
    site_charge = Kokkos::View<double*>("distributed_rism_batch_charge", site_count);
    site_bulk = Kokkos::View<double*>("distributed_rism_batch_bulk", site_count);
    site_weight = Kokkos::View<double*>("distributed_rism_batch_weight", site_count);
    direct_correlation = Kokkos::View<double*>(
        "distributed_rism_batch_direct_correlation",
        coupled ? site_count * site_count : 0);
    auto host_charge = Kokkos::create_mirror_view(site_charge);
    auto host_bulk = Kokkos::create_mirror_view(site_bulk);
    auto host_weight = Kokkos::create_mirror_view(site_weight);
    for (std::size_t site = 0; site < site_count; ++site) {
      const auto& parameters = request.solvent.rism_sites[site];
      host_charge(site) = parameters.charge;
      host_bulk(site) = std::max(parameters.bulk_density, 1e-12);
      const double length = std::max(parameters.correlation_length, h);
      host_weight(site) = std::exp(-(h * h) / (2.0 * length * length)) / 6.0;
    }
    Kokkos::deep_copy(site_charge, host_charge);
    Kokkos::deep_copy(site_bulk, host_bulk);
    Kokkos::deep_copy(site_weight, host_weight);
    if (coupled) {
      auto host_direct = Kokkos::create_mirror_view(direct_correlation);
      for (std::size_t index = 0; index < site_count * site_count; ++index)
        host_direct(index) = request.solvent.rism_direct_correlation[index];
      Kokkos::deep_copy(direct_correlation, host_direct);
    }
    atom_x = Kokkos::View<double*>("distributed_rism_batch_atom_x", nsource);
    atom_y = Kokkos::View<double*>("distributed_rism_batch_atom_y", nsource);
    atom_z = Kokkos::View<double*>("distributed_rism_batch_atom_z", nsource);
    atom_q = Kokkos::View<double*>("distributed_rism_batch_atom_q", nsource);
    auto host_x = Kokkos::create_mirror_view(atom_x);
    auto host_y = Kokkos::create_mirror_view(atom_y);
    auto host_z = Kokkos::create_mirror_view(atom_z);
    auto host_q = Kokkos::create_mirror_view(atom_q);
    std::size_t source_index = 0;
    for_each_electrostatic_source(
        request, [&](const Vec3& position, double charge) {
          host_x(source_index) = position.x;
          host_y(source_index) = position.y;
          host_z(source_index) = position.z;
          host_q(source_index) = charge;
          ++source_index;
        });
    Kokkos::deep_copy(atom_x, host_x);
    Kokkos::deep_copy(atom_y, host_y);
    Kokkos::deep_copy(atom_z, host_z);
    Kokkos::deep_copy(atom_q, host_q);
  } catch (...) {
    allocation_local = false;
  }
  int allocation_status = allocation_local ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &allocation_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!allocation_status)
    throw std::runtime_error(
        "distributed multisite RISM device or host parameter workspace allocation failed on a rank");
  using BatchPolicy = Kokkos::MDRangePolicy<Kokkos::Rank<4>, Kokkos::IndexType<std::size_t>>;
  const std::size_t tile = detail::rism_tile_edge<3>(request.parallel.tile_size);
  BatchPolicy batch_policy(
      {0, 0, 0, 0},
      {static_cast<long long>(z_extents4[0]), static_cast<long long>(z_extents4[1]),
       static_cast<long long>(z_extents4[2]), static_cast<long long>(site_count)},
      {static_cast<long long>(tile), static_cast<long long>(tile),
       static_cast<long long>(tile), 1});
  Kokkos::parallel_for(
      "libsolvent::distributed_rism_batch_initialize", batch_policy,
      KOKKOS_LAMBDA(const std::size_t x, const std::size_t y,
                    const std::size_t z, const std::size_t site) {
        density(x, y, z, site) = Complex(site_bulk(site), 0.0);
        next(x, y, z, site) = Complex(site_bulk(site), 0.0);
      });

  View4D field_z;
  View4D field_xy_hat;
  View4D field_x_hat;
  View4D field_xyz_hat;
  View4D convolution_x_hat;
  View4D convolution_x;
  View4D convolution_xy_hat;
  View4D convolution_z;
  View4D kernel_z;
  View4D kernel_xy_hat;
  View4D kernel_x_hat;
  View4D kernel_xyz_hat;
  if (!custom_pair_kernels) {
    kernel_z = View4D("distributed_rism_batch_kernel_z", z_extents4[0],
                      z_extents4[1], z_extents4[2], site_count);
    kernel_xy_hat = View4D("distributed_rism_batch_kernel_xy_hat", z_extents4[0],
                           z_extents4[1], z_extents4[2], site_count);
    kernel_x_hat = View4D("distributed_rism_batch_kernel_x_hat", x_extents4[0],
                          x_extents4[1], x_extents4[2], site_count);
    kernel_xyz_hat = View4D("distributed_rism_batch_kernel_xyz_hat", x_extents4[0],
                            x_extents4[1], x_extents4[2], site_count);
  }
  View4D pair_kernel_z;
  View4D pair_kernel_xy_hat;
  View4D pair_kernel_x_hat;
  View4D pair_kernel_xyz_hat;
  bool field_allocation_local = true;
  try {
    field_z = View4D("distributed_rism_batch_field_z", z_extents4[0],
                     z_extents4[1], z_extents4[2], site_count);
    field_xy_hat = View4D("distributed_rism_batch_field_xy_hat", z_extents4[0],
                          z_extents4[1], z_extents4[2], site_count);
    field_x_hat = View4D("distributed_rism_batch_field_x_hat", x_extents4[0],
                         x_extents4[1], x_extents4[2], site_count);
    field_xyz_hat = View4D("distributed_rism_batch_field_xyz_hat", x_extents4[0],
                           x_extents4[1], x_extents4[2], site_count);
    convolution_x_hat = View4D("distributed_rism_batch_convolution_x_hat",
                               x_extents4[0], x_extents4[1], x_extents4[2], site_count);
    convolution_x = View4D("distributed_rism_batch_convolution_x", x_extents4[0],
                           x_extents4[1], x_extents4[2], site_count);
    convolution_xy_hat = View4D("distributed_rism_batch_convolution_xy_hat",
                                z_extents4[0], z_extents4[1], z_extents4[2], site_count);
    convolution_z = View4D("distributed_rism_batch_convolution_z", z_extents4[0],
                           z_extents4[1], z_extents4[2], site_count);
    if (!custom_pair_kernels) {
      kernel_z = View4D("distributed_rism_batch_kernel_z", z_extents4[0],
                        z_extents4[1], z_extents4[2], site_count);
      kernel_xy_hat = View4D("distributed_rism_batch_kernel_xy_hat", z_extents4[0],
                             z_extents4[1], z_extents4[2], site_count);
      kernel_x_hat = View4D("distributed_rism_batch_kernel_x_hat", x_extents4[0],
                            x_extents4[1], x_extents4[2], site_count);
      kernel_xyz_hat = View4D("distributed_rism_batch_kernel_xyz_hat", x_extents4[0],
                              x_extents4[1], x_extents4[2], site_count);
    }
    if (custom_pair_kernels) {
      pair_kernel_z = View4D("distributed_rism_pair_kernel_z",
                             pair_z_extents4[0], pair_z_extents4[1],
                             pair_z_extents4[2], pair_count);
      pair_kernel_xy_hat = View4D("distributed_rism_pair_kernel_xy_hat",
                                  pair_z_extents4[0], pair_z_extents4[1],
                                  pair_z_extents4[2], pair_count);
      pair_kernel_x_hat = View4D("distributed_rism_pair_kernel_x_hat",
                                 pair_x_extents4[0], pair_x_extents4[1],
                                 pair_x_extents4[2], pair_count);
      pair_kernel_xyz_hat = View4D("distributed_rism_pair_kernel_xyz_hat",
                                   pair_x_extents4[0], pair_x_extents4[1],
                                   pair_x_extents4[2], pair_count);
      auto host_pair_kernel = Kokkos::create_mirror_view(pair_kernel_z);
      for (std::size_t pair = 0; pair < pair_count; ++pair) {
        const std::size_t pair_offset = pair * n * n * n;
        for (std::size_t z = 0; z < pair_z_extents4[2]; ++z) {
          const std::size_t global_z = z_starts3[2] + z;
          for (std::size_t y = 0; y < n; ++y) {
            for (std::size_t x = 0; x < n; ++x) {
              host_pair_kernel(x, y, z, pair) = Complex(
                  request.solvent.rism_site_convolution_kernels[
                      pair_offset + (global_z * n + y) * n + x],
                  0.0);
            }
          }
        }
      }
      Kokkos::deep_copy(pair_kernel_z, host_pair_kernel);
    }
  } catch (...) {
    field_allocation_local = false;
  }
  int field_allocation_status = field_allocation_local ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &field_allocation_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!field_allocation_status)
    throw std::runtime_error(
        "distributed multisite RISM field or kernel workspace allocation failed on a rank");
  using KernelPolicy = Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::size_t>>;
  bool kernel_setup_local = true;
  try {
    if (!custom_pair_kernels) {
      Kokkos::parallel_for(
          "libsolvent::distributed_rism_batch_kernel", batch_policy,
          KOKKOS_LAMBDA(const std::size_t x, const std::size_t y,
                        const std::size_t z, const std::size_t site) {
            const std::size_t global_z = z_starts3[2] + z;
            double value = 0.0;
            if (y == 0 && global_z == 0 && (x == 1 || x == n - 1)) value = 1.0 / 6.0;
            if (x == 0 && global_z == 0 && (y == 1 || y == n - 1)) value = 1.0 / 6.0;
            if (x == 0 && y == 0 && (global_z == 1 || global_z == n - 1)) value = 1.0 / 6.0;
            kernel_z(x, y, z, site) = Complex(value, 0.0);
          });
      execution_space.fence();
    }
  } catch (...) {
    kernel_setup_local = false;
  }
  int kernel_setup_status = kernel_setup_local ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &kernel_setup_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!kernel_setup_status)
    throw std::runtime_error(
        "distributed multisite RISM kernel initialization failed on a rank");

  using Axes2D = KokkosFFT::axis_type<2>;
  using Axis1D = KokkosFFT::axis_type<1>;
  using Plan4D2 = KokkosFFT::Plan<ExecutionSpace, View4D, View4D, 2>;
  using Plan4D1 = KokkosFFT::Plan<ExecutionSpace, View4D, View4D, 1>;
  std::unique_ptr<Plan4D2> xy_forward;
  std::unique_ptr<Plan4D2> xy_backward;
  std::unique_ptr<Plan4D1> z_forward;
  std::unique_ptr<Plan4D1> z_backward;
  std::unique_ptr<Plan4D2> kernel_xy_forward;
  std::unique_ptr<Plan4D1> kernel_z_forward;
  std::unique_ptr<Plan4D2> pair_kernel_xy_forward;
  std::unique_ptr<Plan4D1> pair_kernel_z_forward;
  std::unique_ptr<DistributedTransposeWorkspace4D> workspace;
  std::unique_ptr<DistributedTransposeWorkspace4D> pair_workspace;
  using ScopedComm = KokkosFFT::Distributed::Impl::ScopedMPIComm<ExecutionSpace>;
  std::unique_ptr<ScopedComm> comm;
  bool setup_local = true;
  try {
    xy_forward = std::make_unique<Plan4D2>(
        execution_space, field_z, field_xy_hat,
        KokkosFFT::Direction::forward, Axes2D{0, 1});
    xy_backward = std::make_unique<Plan4D2>(
        execution_space, convolution_xy_hat, convolution_z,
        KokkosFFT::Direction::backward, Axes2D{0, 1});
    z_forward = std::make_unique<Plan4D1>(
        execution_space, field_x_hat, field_xyz_hat,
        KokkosFFT::Direction::forward, Axis1D{2});
    z_backward = std::make_unique<Plan4D1>(
        execution_space, convolution_x_hat, convolution_x,
        KokkosFFT::Direction::backward, Axis1D{2});
    if (!custom_pair_kernels) {
      kernel_xy_forward = std::make_unique<Plan4D2>(
          execution_space, kernel_z, kernel_xy_hat,
          KokkosFFT::Direction::forward, Axes2D{0, 1});
      kernel_z_forward = std::make_unique<Plan4D1>(
          execution_space, kernel_x_hat, kernel_xyz_hat,
          KokkosFFT::Direction::forward, Axis1D{2});
    }
    if (custom_pair_kernels) {
      pair_kernel_xy_forward = std::make_unique<Plan4D2>(
          execution_space, pair_kernel_z, pair_kernel_xy_hat,
          KokkosFFT::Direction::forward, Axes2D{0, 1});
      pair_kernel_z_forward = std::make_unique<Plan4D1>(
          execution_space, pair_kernel_x_hat, pair_kernel_xyz_hat,
          KokkosFFT::Direction::forward, Axis1D{2});
    }
    const bool device_direct = use_device_direct_mpi(request.parallel);
    workspace = std::make_unique<DistributedTransposeWorkspace4D>(
        make_transpose_workspace4d(buffer_extents, device_direct));
    if (custom_pair_kernels)
      pair_workspace = std::make_unique<DistributedTransposeWorkspace4D>(
          make_transpose_workspace4d(pair_buffer_extents, device_direct));
    comm = std::make_unique<ScopedComm>(MPI_COMM_WORLD, execution_space);
  } catch (...) {
    setup_local = false;
  }
  int setup_status = setup_local ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &setup_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!setup_status)
    throw std::runtime_error(
        "distributed multisite RISM FFT plan or transpose workspace setup failed on a rank");
  if (!custom_pair_kernels) {
    kernel_xy_forward->execute_impl(kernel_z, kernel_xy_hat);
    transpose_z_x_4d(kernel_xy_hat, kernel_x_hat, buffer_extents, *workspace,
                     execution_space, *comm, KokkosFFT::Direction::forward);
    kernel_z_forward->execute_impl(kernel_x_hat, kernel_xyz_hat);
  }
  if (custom_pair_kernels) {
    pair_kernel_xy_forward->execute_impl(pair_kernel_z, pair_kernel_xy_hat);
    transpose_z_x_4d(pair_kernel_xy_hat, pair_kernel_x_hat, pair_buffer_extents,
                     *pair_workspace, execution_space, *comm,
                     KokkosFFT::Direction::forward);
    pair_kernel_z_forward->execute_impl(pair_kernel_x_hat, pair_kernel_xyz_hat);
  }

  double residual = 0.0;
  std::size_t iterations = 0;
  BatchPolicy grid_policy(
      {0, 0, 0, 0},
      {static_cast<long long>(z_extents4[0]), static_cast<long long>(z_extents4[1]),
       static_cast<long long>(z_extents4[2]), static_cast<long long>(site_count)},
      {static_cast<long long>(tile), static_cast<long long>(tile),
       static_cast<long long>(tile), 1});
  const std::size_t local_cells = z_extents4[0] * z_extents4[1] *
                                  z_extents4[2] * site_count;
  BatchPolicy frequency_policy(
      {0, 0, 0, 0},
      {static_cast<long long>(x_extents4[0]), static_cast<long long>(x_extents4[1]),
       static_cast<long long>(x_extents4[2]), static_cast<long long>(site_count)},
      {static_cast<long long>(tile), static_cast<long long>(tile),
       static_cast<long long>(tile), 1});
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
    Kokkos::parallel_for(
        "libsolvent::distributed_rism_batch_pack", grid_policy,
        KOKKOS_LAMBDA(const std::size_t x, const std::size_t y,
                      const std::size_t z, const std::size_t site) {
          field_z(x, y, z, site) = density(x, y, z, site) -
                                   Complex(site_bulk(site), 0.0);
        });
    xy_forward->execute_impl(field_z, field_xy_hat);
    transpose_z_x_4d(field_xy_hat, field_x_hat, buffer_extents, *workspace,
                     execution_space, *comm, KokkosFFT::Direction::forward);
    z_forward->execute_impl(field_x_hat, field_xyz_hat);
    Kokkos::parallel_for(
        "libsolvent::distributed_rism_batch_frequency_product", frequency_policy,
        KOKKOS_LAMBDA(const std::size_t x, const std::size_t y,
                      const std::size_t z, const std::size_t site) {
          if (custom_pair_kernels) {
            Complex value(0.0, 0.0);
            for (std::size_t source_site = 0; source_site < site_count;
                 ++source_site) {
              value += field_xyz_hat(x, y, z, source_site) *
                       pair_kernel_xyz_hat(x, y, z,
                                           site * site_count + source_site) /
                       site_bulk(source_site);
            }
            convolution_x_hat(x, y, z, site) = value;
          } else {
            convolution_x_hat(x, y, z, site) =
                field_xyz_hat(x, y, z, site) * kernel_xyz_hat(x, y, z, site);
          }
        });
    z_backward->execute_impl(convolution_x_hat, convolution_x);
    transpose_z_x_4d(convolution_x, convolution_xy_hat, buffer_extents,
                     *workspace, execution_space, *comm,
                     KokkosFFT::Direction::backward);
    xy_backward->execute_impl(convolution_xy_hat, convolution_z);
    Kokkos::parallel_for(
        "libsolvent::distributed_rism_batch_update", grid_policy,
        KOKKOS_LAMBDA(const std::size_t x, const std::size_t y,
                      const std::size_t z, const std::size_t site) {
          const std::size_t global_z = z_starts3[2] + z;
          const Vec3 point{static_cast<double>(x) * h - center,
                           static_cast<double>(y) * h - center,
                           static_cast<double>(global_z) * h - center};
          double potential = 0.0;
          for (std::size_t atom = 0; atom < atom_x.extent(0); ++atom) {
            const double dx = point.x - atom_x(atom);
            const double dy = point.y - atom_y(atom);
            const double dz = point.z - atom_z(atom);
            const double radius = Kokkos::sqrt(dx * dx + dy * dy + dz * dz + 1e-16);
            potential += atom_q(atom) / (radius > 0.5 * h ? radius : 0.5 * h);
          }
          const double bulk = site_bulk(site);
          const double site_potential = site_charge(site) * potential;
          double correlation_term = 0.0;
          if (custom_pair_kernels) {
            correlation_term = convolution_z(x, y, z, site).real();
          } else if (coupled) {
            for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
              correlation_term += direct_correlation(site * site_count + source_site) *
                                  (6.0 * convolution_z(x, y, z, source_site).real() /
                                   site_bulk(source_site));
            }
          } else {
            const double neighbour_excess = convolution_z(x, y, z, site).real() / bulk;
            correlation_term = (6.0 * site_weight(site)) * neighbour_excess;
          }
          const double argument = -request.rism_reference_electrostatic_scale * site_potential * site_potential +
                                  correlation_term;
          const double bounded = argument < -50.0 ? -50.0 : (argument > 50.0 ? 50.0 : argument);
          const double ratio = hnc_closure
                                   ? Kokkos::exp(bounded)
                                   : (bounded < 0.0 ? Kokkos::exp(bounded) : 1.0 + bounded);
          const double target = bulk * (ratio > 0.0 ? ratio : 0.0);
          next(x, y, z, site) = (1.0 - mixing) * density(x, y, z, site) +
                                mixing * target;
        });
    double local_residual = 0.0;
    Kokkos::parallel_reduce(
        "libsolvent::distributed_rism_batch_residual",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, local_cells),
        KOKKOS_LAMBDA(const std::size_t linear, double& value) {
          const std::size_t site = linear % site_count;
          const std::size_t cell = linear / site_count;
          const std::size_t z = cell / (z_extents4[0] * z_extents4[1]);
          const std::size_t y = (cell / z_extents4[0]) % z_extents4[1];
          const std::size_t x = cell % z_extents4[0];
          value = Kokkos::max(value, Kokkos::abs(next(x, y, z, site).real() -
                                                   density(x, y, z, site).real()));
        },
        Kokkos::Max<double>(local_residual));
    std::swap(density, next);
    execution_space.fence();
    MPI_Allreduce(&local_residual, &residual, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    iterations = iter + 1;
    if (residual < request.convergence_threshold) break;
  }

  double local_energy = 0.0;
  Kokkos::parallel_reduce(
      "libsolvent::distributed_rism_batch_energy",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, local_cells),
      KOKKOS_LAMBDA(const std::size_t linear, double& value) {
        const std::size_t site = linear % site_count;
        const std::size_t cell = linear / site_count;
        const std::size_t z = cell / (z_extents4[0] * z_extents4[1]);
        const std::size_t y = (cell / z_extents4[0]) % z_extents4[1];
        const std::size_t x = cell % z_extents4[0];
        value += 0.5 * (density(x, y, z, site).real() - site_bulk(site)) * h * h * h;
      },
      local_energy);
  execution_space.fence();
  double energy = 0.0;
  MPI_Allreduce(&local_energy, &energy, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  Kokkos::fence();
  decltype(Kokkos::create_mirror_view(density)) host_density;
  bool host_export_local = true;
  try {
    host_density = Kokkos::create_mirror_view(density);
    Kokkos::deep_copy(host_density, density);
  } catch (...) {
    host_export_local = false;
  }
  int host_export_status = host_export_local ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &host_export_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!host_export_status)
    throw std::runtime_error(
        "distributed multisite RISM host density mirror allocation failed on a rank");
  const std::size_t plane = n * n;
  const std::size_t local_z = z_extents3[2];
  SolvationResult result;
  result.energy = energy;
  result.iterations = iterations;
  result.residual = residual;
  result.converged = residual < request.convergence_threshold;
  result.global_grid_points = n;
  result.grid_z_begin = z_starts3[2];
  result.grid_z_extent = local_z;
  result.distributed = world > 1;
  result.density_site_count = site_count;
  const std::size_t maximum = std::vector<double>().max_size();
  const bool output_representable = local_z == 0 ||
      site_count <= maximum / (local_z * plane);
  const std::size_t output_size = output_representable
      ? site_count * local_z * plane : 0;
  int output_layout_status = output_representable && output_size <= maximum ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &output_layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!output_layout_status)
    throw std::length_error(
        "distributed multisite RISM density export exceeds the addressable range");
  bool output_allocated = true;
  try { result.solvent_density.resize(output_size); }
  catch (...) { output_allocated = false; }
  int output_status = output_allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &output_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!output_status)
    throw std::runtime_error(
        "distributed multisite RISM density export allocation failed on a rank");
  for (std::size_t site = 0; site < site_count; ++site)
    for (std::size_t z = 0; z < local_z; ++z)
      for (std::size_t y = 0; y < n; ++y)
        for (std::size_t x = 0; x < n; ++x)
          result.solvent_density[site * local_z * plane + (z * n + y) * n + x] =
              host_density(x, y, z, site).real();
  return result;
}

}  // namespace

SolvationResult solve_rism3d_mpi_kokkos_fft(const SolvationRequest& request) {
  const std::size_t site_count =
      std::max<std::size_t>(request.solvent.rism_sites.size(), 1);
  if (site_count > 1) return solve_distributed_fft_multisite(request);
  SolvationRequest single = request;
  if (request.solvent.rism_sites.empty()) {
    // The historical single-site kernel has unit reduced potential charge;
    // preserve that convention when adapting it to the site-batched FFT path.
    single.solvent.rism_sites = {{"default", 1.0, request.rism_bulk_density,
                                  request.rism_correlation_length}};
  }
  SolvationResult result;
  result.density_site_count = site_count;
  result.distributed = true;
  result.converged = true;
  result.global_grid_points = std::max<std::size_t>(request.grid_points, 4);
  std::vector<std::vector<double>> per_site;
  per_site.reserve(site_count);
  for (std::size_t site = 0; site < site_count; ++site) {
    const auto solved = solve_distributed_fft_site(single, site);
    result.energy += solved.energy;
    result.iterations = std::max(result.iterations, solved.iterations);
    result.residual = std::max(result.residual, solved.residual);
    result.converged = result.converged && solved.converged;
    result.grid_z_begin = solved.global_z_begin;
    result.grid_z_extent = solved.local_z_extent;
    per_site.push_back(solved.density);
  }
  const std::size_t local_volume = result.grid_z_extent * result.global_grid_points *
                                   result.global_grid_points;
  result.solvent_density.resize(site_count * local_volume);
  for (std::size_t site = 0; site < site_count; ++site)
    std::copy(per_site[site].begin(), per_site[site].end(),
              result.solvent_density.begin() + site * local_volume);
  return result;
}

}  // namespace libsolvent
#endif
