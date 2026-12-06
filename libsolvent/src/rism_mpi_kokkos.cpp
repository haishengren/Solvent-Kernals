#include "libsolvent/rism.hpp"
#include "libsolvent/parallel.hpp"
#include "libsolvent/partition.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(LIBSOLVENT_HAS_MPI) && defined(LIBSOLVENT_HAS_KOKKOS)
#include <Kokkos_Core.hpp>
#include "rism_kokkos_policy.hpp"
#include <mpi.h>

namespace libsolvent {
namespace {
KOKKOS_INLINE_FUNCTION std::size_t periodic_index(std::size_t i, int delta, std::size_t n) {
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

KOKKOS_INLINE_FUNCTION std::size_t multisite_index(std::size_t x, std::size_t y, std::size_t z,
                                                   std::size_t site, std::size_t n,
                                                   std::size_t site_count) {
  return ((z * n + y) * n + x) * site_count + site;
}

KOKKOS_INLINE_FUNCTION std::size_t grid_index(std::size_t x, std::size_t y,
                                             std::size_t z, std::size_t n) {
  return (z * n + y) * n + x;
}

// The electrostatic source field depends on geometry, not the current RISM
// density or solvent site. Cache only interior cells, shared by every site,
// and rebuild on each solve so displaced derivative requests get fresh data.
Kokkos::View<double*> make_external_potential(
    const Kokkos::View<double*>& source_x,
    const Kokkos::View<double*>& source_y,
    const Kokkos::View<double*>& source_z,
    const Kokkos::View<double*>& source_q,
    std::size_t n, std::size_t z_begin, std::size_t z_extent, double h,
    const Kokkos::DefaultExecutionSpace& execution_space) {
  const std::size_t maximum = std::vector<double>().max_size();
  if (n == 0 || n > maximum / n)
    throw std::length_error(
        "MPI Kokkos RISM external-potential plane exceeds the addressable range");
  const std::size_t plane = n * n;
  if (z_extent > maximum / plane)
    throw std::length_error(
        "MPI Kokkos RISM external-potential slab exceeds the addressable range");
  const std::size_t count = plane * z_extent;
  if (count > maximum)
    throw std::length_error(
        "MPI Kokkos RISM external-potential view exceeds the addressable range");
  const double center = 0.5 * static_cast<double>(n - 1) * h;
  Kokkos::View<double*> potential("mpi_rism_external_potential", count);
  using Policy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                                     Kokkos::IndexType<std::size_t>>;
  Kokkos::parallel_for(
      "libsolvent::mpi_rism_prepare_potential", Policy(execution_space, 0, count),
      KOKKOS_LAMBDA(const std::size_t cell) {
        const std::size_t x = cell % n;
        const std::size_t y = (cell / n) % n;
        const std::size_t z = z_begin + cell / (n * n);
        const double point_x = static_cast<double>(x) * h - center;
        const double point_y = static_cast<double>(y) * h - center;
        const double point_z = static_cast<double>(z) * h - center;
        double value = 0.0;
        for (std::size_t source = 0; source < source_x.extent(0); ++source) {
          const double dx = point_x - source_x(source);
          const double dy = point_y - source_y(source);
          const double dz = point_z - source_z(source);
          const double radius = Kokkos::sqrt(dx * dx + dy * dy + dz * dz + 1e-16);
          value += source_q(source) / (radius > 0.5 * h ? radius : 0.5 * h);
        }
        potential(cell) = value;
      });
  return potential;
}

struct DeviceHalo {
  std::size_t plane{0};
  Kokkos::View<double*> send_lower, send_upper, recv_lower, recv_upper;
  Kokkos::View<double*, Kokkos::HostSpace> h_send_lower, h_send_upper, h_recv_lower, h_recv_upper;
  MPI_Request requests[4]{MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  bool host_staged{true};
  bool active{false};
  bool persistent_initialized{false};
};

DeviceHalo make_halo(std::size_t plane, bool host_staged) {
  DeviceHalo halo;
  halo.plane = plane; halo.host_staged = host_staged;
  if (host_staged) {
    halo.h_send_lower = Kokkos::View<double*, Kokkos::HostSpace>("h_send_lower", plane);
    halo.h_send_upper = Kokkos::View<double*, Kokkos::HostSpace>("h_send_upper", plane);
    halo.h_recv_lower = Kokkos::View<double*, Kokkos::HostSpace>("h_recv_lower", plane);
    halo.h_recv_upper = Kokkos::View<double*, Kokkos::HostSpace>("h_recv_upper", plane);
  }
  return halo;
}

void begin_halo(DeviceHalo& halo, const Kokkos::View<double*>& density, std::size_t lower_offset, std::size_t upper_offset,
                int rank, int world, Kokkos::DefaultExecutionSpace& execution_space) {
  const int previous = (rank + world - 1) % world;
  const int next_rank = (rank + 1) % world;
  if (world == 1) {
    auto lower = Kokkos::subview(density, std::make_pair(lower_offset, lower_offset + halo.plane));
    auto upper = Kokkos::subview(density, std::make_pair(upper_offset, upper_offset + halo.plane));
    auto lower_halo = Kokkos::subview(density, std::make_pair(std::size_t(0), halo.plane));
    auto upper_halo = Kokkos::subview(density, std::make_pair(upper_offset + halo.plane, upper_offset + 2*halo.plane));
    Kokkos::deep_copy(execution_space, lower_halo, upper);
    Kokkos::deep_copy(execution_space, upper_halo, lower);
    execution_space.fence();
    return;
  }
  if (halo.plane > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("MPI halo plane exceeds the MPI int count limit");
  }
  // MPI may read or write device-resident buffers directly in DeviceDirect
  // mode. Complete the previous Kokkos work before handing those pointers to
  // MPI; the host-staged path also benefits from the same ordering guarantee.
  execution_space.fence();
  auto lower = Kokkos::subview(density, std::make_pair(lower_offset, lower_offset + halo.plane));
  auto upper = Kokkos::subview(density, std::make_pair(upper_offset, upper_offset + halo.plane));
  if (halo.host_staged) {
    Kokkos::deep_copy(halo.h_send_lower, lower);
    Kokkos::deep_copy(halo.h_send_upper, upper);
    execution_space.fence();
    if (!halo.persistent_initialized) {
      MPI_Recv_init(halo.h_recv_upper.data(), static_cast<int>(halo.plane),
                    MPI_DOUBLE, next_rank, 801, MPI_COMM_WORLD,
                    &halo.requests[0]);
      MPI_Send_init(halo.h_send_lower.data(), static_cast<int>(halo.plane),
                    MPI_DOUBLE, previous, 801, MPI_COMM_WORLD,
                    &halo.requests[1]);
      MPI_Recv_init(halo.h_recv_lower.data(), static_cast<int>(halo.plane),
                    MPI_DOUBLE, previous, 802, MPI_COMM_WORLD,
                    &halo.requests[2]);
      MPI_Send_init(halo.h_send_upper.data(), static_cast<int>(halo.plane),
                    MPI_DOUBLE, next_rank, 802, MPI_COMM_WORLD,
                    &halo.requests[3]);
      halo.persistent_initialized = true;
    }
  } else {
    // Device views are exchanged from the current density allocation. The
    // solver swaps density/next after every iteration, so those pointers are
    // intentionally registered afresh instead of being reused persistently.
    MPI_Irecv(density.data(), static_cast<int>(halo.plane), MPI_DOUBLE,
              previous, 802, MPI_COMM_WORLD, &halo.requests[0]);
    MPI_Isend(density.data() + lower_offset, static_cast<int>(halo.plane),
              MPI_DOUBLE, previous, 801, MPI_COMM_WORLD, &halo.requests[1]);
    MPI_Irecv(density.data() + upper_offset + halo.plane,
              static_cast<int>(halo.plane), MPI_DOUBLE, next_rank, 801,
              MPI_COMM_WORLD, &halo.requests[2]);
    MPI_Isend(density.data() + upper_offset, static_cast<int>(halo.plane),
              MPI_DOUBLE, next_rank, 802, MPI_COMM_WORLD, &halo.requests[3]);
  }
  if (halo.persistent_initialized)
    MPI_Startall(4, halo.requests);
  halo.active = true;
}

void finish_halo(DeviceHalo& halo, const Kokkos::View<double*>& density, std::size_t lower_halo_offset,
                 std::size_t upper_halo_offset, Kokkos::DefaultExecutionSpace& execution_space) {
  if (!halo.active) return;
  MPI_Waitall(4, halo.requests, MPI_STATUSES_IGNORE);
  if (!halo.host_staged) {
    // Make externally written device halos visible to subsequent kernels.
    execution_space.fence();
  }
  if (halo.host_staged) {
    auto lower_halo = Kokkos::subview(density, std::make_pair(lower_halo_offset, lower_halo_offset + halo.plane));
    auto upper_halo = Kokkos::subview(density, std::make_pair(upper_halo_offset, upper_halo_offset + halo.plane));
    Kokkos::deep_copy(execution_space, lower_halo, halo.h_recv_lower);
    Kokkos::deep_copy(execution_space, upper_halo, halo.h_recv_upper);
    execution_space.fence();
  }
  halo.active = false;
}

void release_halo(DeviceHalo& halo) {
  if (halo.active) {
    MPI_Waitall(4, halo.requests, MPI_STATUSES_IGNORE);
    halo.active = false;
  }
  if (halo.persistent_initialized) {
    for (auto& request : halo.requests)
      MPI_Request_free(&request);
    halo.persistent_initialized = false;
  }
}
}

SolvationResult solve_rism3d_mpi_kokkos(const SolvationRequest& request) {
  int initialized = 0; MPI_Initialized(&initialized);
  if (!initialized) throw std::runtime_error("MPI backend requires MPI_Init before solve()");
  int rank = 0, world = 1; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &world);
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const auto tile = partition_z_slab(n, 1, rank, world);
  const std::size_t maximum = std::vector<double>().max_size();
  const bool plane_representable = n <= maximum / std::max<std::size_t>(n, 1);
  const std::size_t plane = plane_representable ? n * n : 0;
  const bool local_planes_representable =
      plane_representable && tile.interior_z <= maximum - 2 &&
      (plane == 0 || tile.interior_z + 2 <= maximum / plane);
  const std::size_t local_total = local_planes_representable
      ? plane * (tile.interior_z + 2) : 0;
  int layout_status = local_planes_representable && local_total <= maximum ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!layout_status)
    throw std::length_error(
        "MPI Kokkos RISM local grid exceeds the addressable range");
  const double h = std::max(request.grid_spacing, 1e-3);
  const double bulk = std::max(request.rism_bulk_density, 1e-12);
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const bool hnc_closure = request.rism_closure == RismClosure::HNC;
  const double correlation_length = std::max(request.rism_correlation_length, h);
  const double correlation_weight = std::exp(-(h*h) / (2.0*correlation_length*correlation_length)) / 6.0;
  Kokkos::DefaultExecutionSpace execution_space;
  const std::size_t nsource = electrostatic_source_count(request);
  const bool direct = use_device_direct_mpi(request.parallel);
  Kokkos::View<double*> density, next;
  Kokkos::View<double*> atom_x, atom_y, atom_z, atom_q;
  Kokkos::View<double*> external_potential;
  DeviceHalo halo;
  bool allocation_status_local = true;
  try {
    density = Kokkos::View<double*>("mpi_rism_density", local_total);
    next = Kokkos::View<double*>("mpi_rism_density_next", local_total);
    Kokkos::deep_copy(density, bulk);
    Kokkos::deep_copy(next, bulk);
    atom_x = Kokkos::View<double*>("mpi_atom_x", nsource);
    atom_y = Kokkos::View<double*>("mpi_atom_y", nsource);
    atom_z = Kokkos::View<double*>("mpi_atom_z", nsource);
    atom_q = Kokkos::View<double*>("mpi_atom_q", nsource);
    auto hx = Kokkos::create_mirror_view(atom_x);
    auto hy = Kokkos::create_mirror_view(atom_y);
    auto hz = Kokkos::create_mirror_view(atom_z);
    auto hq = Kokkos::create_mirror_view(atom_q);
    std::size_t source_index = 0;
    for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
      hx(source_index)=position.x; hy(source_index)=position.y;
      hz(source_index)=position.z; hq(source_index)=charge; ++source_index;
    });
    Kokkos::deep_copy(atom_x,hx); Kokkos::deep_copy(atom_y,hy);
    Kokkos::deep_copy(atom_z,hz); Kokkos::deep_copy(atom_q,hq);
    external_potential = make_external_potential(
        atom_x, atom_y, atom_z, atom_q, n, tile.global_z_begin,
        tile.interior_z, h, execution_space);
    halo = make_halo(plane, !direct);
    execution_space.fence();
  } catch (...) {
    allocation_status_local = false;
  }
  int allocation_status = allocation_status_local ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &allocation_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!allocation_status)
    throw std::runtime_error(
        "MPI Kokkos RISM device or host workspace allocation failed on a rank");
  double global_residual = 0.0; std::size_t iterations = 0;
  double pending_local_residual = 0.0;
  MPI_Request residual_request = MPI_REQUEST_NULL;
  bool residual_in_flight = false;
  const std::size_t tile_size = detail::rism_tile_edge<2>(request.parallel.tile_size);
  using Policy = Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::IndexType<std::size_t>>;
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
    begin_halo(halo, density, plane, tile.interior_z*plane, rank, world, execution_space);
    auto update = [&](std::size_t z_begin, std::size_t z_end) {
      if (z_begin >= z_end) return;
      // Kokkos' MDRangePolicy stores bounds in its signed index type.  The
      // slab offsets are size_t because they index the local view, so cast
      // them explicitly here instead of relying on a narrowing conversion in
      // the initializer list (which is rejected by Clang on macOS).
      Policy policy(
        {0, 0, static_cast<long long>(z_begin)},
        {static_cast<long long>(n), static_cast<long long>(n), static_cast<long long>(z_end)},
        {static_cast<long long>(tile_size), static_cast<long long>(tile_size), 1});
      Kokkos::parallel_for("libsolvent::mpi_rism_update", policy, KOKKOS_LAMBDA(const std::size_t x, const std::size_t y, const std::size_t z) {
        const double potential = external_potential(grid_index(x,y,z-1,n));
        const double neighbour_excess = (density(grid_index(periodic_index(x,-1,n),y,z,n)) + density(grid_index(periodic_index(x,1,n),y,z,n)) +
          density(grid_index(x,periodic_index(y,-1,n),z,n)) + density(grid_index(x,periodic_index(y,1,n),z,n)) +
          density(grid_index(x,y,z-1,n)) + density(grid_index(x,y,z+1,n)) - 6.0*bulk)/bulk;
        const double argument=-request.rism_reference_electrostatic_scale*potential*potential+correlation_weight*neighbour_excess;
        const double bounded=argument<-50.0?-50.0:(argument>50.0?50.0:argument);
        const double ratio=hnc_closure?Kokkos::exp(bounded):(bounded<0.0?Kokkos::exp(bounded):1.0+bounded);
        const double target=bulk*(ratio>0.0?ratio:0.0);
        const std::size_t k=grid_index(x,y,z,n);
        next(k)=(1.0-mixing)*density(k)+mixing*target;
      });
    };
    if (tile.interior_z > 2) update(2, tile.interior_z);
    // The previous iteration's scalar reduction can progress while this
    // iteration computes its interior planes.  Waiting here preserves the
    // original stopping point before boundary planes are committed.
    if (residual_in_flight) {
      MPI_Wait(&residual_request, MPI_STATUS_IGNORE);
      residual_in_flight = false;
      if (global_residual < request.convergence_threshold) {
        finish_halo(halo, density, 0, (tile.interior_z + 1) * plane,
                    execution_space);
        break;
      }
    }
    // Keep the interior kernel asynchronous so it can overlap MPI halo
    // progress. finish_halo() waits for MPI and fences before the boundary
    // planes are updated.
    finish_halo(halo, density, 0, (tile.interior_z+1)*plane, execution_space);
    update(1, 2);
    if (tile.interior_z > 1) update(tile.interior_z, tile.interior_z+1);
    double local_residual = 0.0;
    Kokkos::parallel_reduce("libsolvent::mpi_rism_residual", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(plane,(tile.interior_z+1)*plane), KOKKOS_LAMBDA(const std::size_t k, double& value) {
      value=Kokkos::max(value,Kokkos::abs(next(k)-density(k)));
    }, Kokkos::Max<double>(local_residual));
    std::swap(density,next); ++iterations;
    // MPI consumes the host reduction result.  Fence explicitly here so a
    // CUDA/HIP/SYCL execution space cannot leave the scalar update pending
    // while another rank enters the collective.
    execution_space.fence();
    pending_local_residual = local_residual;
    MPI_Iallreduce(&pending_local_residual, &global_residual, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD, &residual_request);
    residual_in_flight = true;
    if (iter + 1 == request.max_iterations) {
      MPI_Wait(&residual_request, MPI_STATUS_IGNORE);
      residual_in_flight = false;
      break;
    }
  }
  double local_energy=0.0;
  Kokkos::parallel_reduce("libsolvent::mpi_rism_energy", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(plane,(tile.interior_z+1)*plane), KOKKOS_LAMBDA(const std::size_t k,double& value) {
    value += 0.5*(density(k)-bulk)*h*h*h;
  },local_energy);
  execution_space.fence();
  double energy=0.0; MPI_Allreduce(&local_energy,&energy,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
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
        "MPI Kokkos RISM host density mirror allocation failed on a rank");
  const bool output_representable = tile.interior_z == 0 ||
      plane <= maximum / tile.interior_z;
  const std::size_t output_size = output_representable
      ? plane * tile.interior_z : 0;
  int output_layout_status = output_representable && output_size <= maximum ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &output_layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!output_layout_status)
    throw std::length_error(
        "MPI Kokkos RISM density export exceeds the addressable range");
  std::vector<double> local_density;
  bool output_allocated = true;
  try { local_density.resize(output_size); }
  catch (...) { output_allocated = false; }
  int output_status = output_allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &output_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!output_status)
    throw std::runtime_error(
        "MPI Kokkos RISM density export allocation failed on a rank");
  for(std::size_t z=0;z<tile.interior_z;++z) for(std::size_t k=0;k<plane;++k) local_density[z*plane+k]=host_density[(z+1)*plane+k];
  SolvationResult result;
  result.energy = energy;
  result.solvent_density = std::move(local_density);
  result.iterations = iterations;
  result.residual = global_residual;
  result.converged = global_residual < request.convergence_threshold;
  result.global_grid_points=n; result.grid_z_begin=tile.global_z_begin; result.grid_z_extent=tile.interior_z; result.distributed=world>1;
  release_halo(halo);
  return result;
}

// Multi-site variant.  The storage order is z-major with the site index as
// the innermost coordinate.  Consequently a complete z-plane for every site
// is contiguous, so all solvent sites share one halo exchange per iteration.
SolvationResult solve_rism3d_mpi_kokkos_multisite(const SolvationRequest& request) {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) throw std::runtime_error("MPI backend requires MPI_Init before solve()");
  int rank = 0, world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);

  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const auto tile = partition_z_slab(n, 1, rank, world);
  const std::size_t site_count = request.solvent.rism_sites.size();
  if (site_count < 2) return solve_rism3d_mpi_kokkos(request);
  const std::size_t maximum = std::vector<double>().max_size();
  if (n > maximum / std::max<std::size_t>(n, 1))
    throw std::length_error("MPI Kokkos multisite grid plane exceeds the addressable range");
  const std::size_t plane = n * n;
  if (site_count > maximum / std::max<std::size_t>(plane, 1))
    throw std::length_error("MPI Kokkos multisite site-plane size exceeds the addressable range");
  const std::size_t site_plane = plane * site_count;
  const std::size_t maximum_planes = maximum / std::max<std::size_t>(site_plane, 1);
  if (maximum_planes < 2 || tile.interior_z > maximum_planes - 2)
    throw std::length_error("MPI Kokkos multisite local grid size exceeds the addressable range");
  const std::size_t local_total = site_plane * (tile.interior_z + 2);
  int layout_status = local_total <= maximum ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!layout_status)
    throw std::length_error(
        "MPI Kokkos multisite local grid exceeds the addressable range");
  const double h = std::max(request.grid_spacing, 1e-3);
  const double mixing = std::clamp(request.rism_mixing, 0.0, 1.0);
  const bool coupled = has_rism_direct_correlation(request.solvent);
  const bool hnc_closure = request.rism_closure == RismClosure::HNC;
  if (coupled && site_count > maximum / site_count)
    throw std::length_error("MPI Kokkos multisite correlation matrix exceeds the addressable range");

  Kokkos::DefaultExecutionSpace execution_space;
  const std::size_t nsource = electrostatic_source_count(request);
  Kokkos::View<double*> density, next;
  Kokkos::View<double*> site_charge, site_bulk, site_correlation_weight;
  Kokkos::View<double*> direct_correlation;
  Kokkos::View<double*> atom_x, atom_y, atom_z, atom_q;
  Kokkos::View<double*> external_potential;
  const bool direct = use_device_direct_mpi(request.parallel);
  DeviceHalo halo;
  bool allocation_status_local = true;
  try {
    density = Kokkos::View<double*>("mpi_multisite_rism_density", local_total);
    next = Kokkos::View<double*>("mpi_multisite_rism_density_next", local_total);
    site_charge = Kokkos::View<double*>("mpi_multisite_charge", site_count);
    site_bulk = Kokkos::View<double*>("mpi_multisite_bulk", site_count);
    site_correlation_weight = Kokkos::View<double*>(
        "mpi_multisite_correlation_weight", site_count);
    direct_correlation = Kokkos::View<double*>(
        "mpi_multisite_direct_correlation",
        coupled ? site_count * site_count : 0);
    auto h_charge = Kokkos::create_mirror_view(site_charge);
    auto h_bulk = Kokkos::create_mirror_view(site_bulk);
    auto h_weight = Kokkos::create_mirror_view(site_correlation_weight);
    for (std::size_t site = 0; site < site_count; ++site) {
      const auto& parameters = request.solvent.rism_sites[site];
      h_charge(site) = parameters.charge;
      h_bulk(site) = std::max(parameters.bulk_density, 1e-12);
      const double correlation_length = std::max(parameters.correlation_length, h);
      h_weight(site) = std::exp(-(h * h) /
                                (2.0 * correlation_length * correlation_length)) /
                       6.0;
    }
    Kokkos::deep_copy(site_charge, h_charge);
    Kokkos::deep_copy(site_bulk, h_bulk);
    Kokkos::deep_copy(site_correlation_weight, h_weight);
    if (coupled) {
      auto h_direct = Kokkos::create_mirror_view(direct_correlation);
      for (std::size_t row = 0; row < site_count; ++row) {
        for (std::size_t column = 0; column < site_count; ++column) {
          h_direct(row * site_count + column) =
              rism_direct_correlation_value(request.solvent, row, column, 0.0);
        }
      }
      Kokkos::deep_copy(direct_correlation, h_direct);
    }

    atom_x = Kokkos::View<double*>("mpi_multisite_atom_x", nsource);
    atom_y = Kokkos::View<double*>("mpi_multisite_atom_y", nsource);
    atom_z = Kokkos::View<double*>("mpi_multisite_atom_z", nsource);
    atom_q = Kokkos::View<double*>("mpi_multisite_atom_q", nsource);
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
    external_potential = make_external_potential(
        atom_x, atom_y, atom_z, atom_q, n, tile.global_z_begin,
        tile.interior_z, h, execution_space);
    halo = make_halo(site_plane, !direct);
    execution_space.fence();
  } catch (...) {
    allocation_status_local = false;
  }
  int allocation_status = allocation_status_local ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &allocation_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!allocation_status)
    throw std::runtime_error(
        "MPI Kokkos multisite device or host workspace allocation failed on a rank");
  Kokkos::parallel_for(
      "libsolvent::mpi_multisite_rism_initialize", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(0, local_total),
      KOKKOS_LAMBDA(const std::size_t linear) {
        const std::size_t site = linear % site_count;
        density(linear) = site_bulk(site);
        next(linear) = site_bulk(site);
      });

  const std::size_t tile_size = detail::rism_tile_edge<2>(request.parallel.tile_size);
  using Policy = Kokkos::MDRangePolicy<Kokkos::Rank<4>, Kokkos::IndexType<std::size_t>>;
  double global_residual = 0.0;
  double pending_local_residual = 0.0;
  MPI_Request residual_request = MPI_REQUEST_NULL;
  bool residual_in_flight = false;
  std::size_t iterations = 0;
  for (std::size_t iter = 0; iter < request.max_iterations; ++iter) {
    begin_halo(halo, density, site_plane, tile.interior_z * site_plane, rank, world, execution_space);
    auto update = [&](std::size_t z_begin, std::size_t z_end) {
      if (z_begin >= z_end) return;
      Policy policy(
          {0, 0, static_cast<long long>(z_begin), 0},
          {static_cast<long long>(n), static_cast<long long>(n), static_cast<long long>(z_end),
           static_cast<long long>(site_count)},
          {static_cast<long long>(tile_size), static_cast<long long>(tile_size), 1, 1});
      Kokkos::parallel_for(
          "libsolvent::mpi_multisite_rism_update", policy,
          KOKKOS_LAMBDA(const std::size_t x, const std::size_t y, const std::size_t z,
                        const std::size_t site) {
            const std::size_t k = multisite_index(x, y, z, site, n, site_count);
            const double bulk = site_bulk(site);
            const double potential = external_potential(grid_index(x,y,z-1,n));
            double correlation_term = 0.0;
            if (coupled) {
              for (std::size_t source_site = 0; source_site < site_count; ++source_site) {
                const double source_bulk = site_bulk(source_site);
                const double source_excess =
                    (density(multisite_index(periodic_index(x, -1, n), y, z, source_site, n, site_count)) +
                     density(multisite_index(periodic_index(x, 1, n), y, z, source_site, n, site_count)) +
                     density(multisite_index(x, periodic_index(y, -1, n), z, source_site, n, site_count)) +
                     density(multisite_index(x, periodic_index(y, 1, n), z, source_site, n, site_count)) +
                     density(multisite_index(x, y, z - 1, source_site, n, site_count)) +
                     density(multisite_index(x, y, z + 1, source_site, n, site_count)) -
                     6.0 * source_bulk) / source_bulk;
                correlation_term += direct_correlation(site * site_count + source_site) * source_excess;
              }
            } else {
              const double neighbour_excess =
                  (density(multisite_index(periodic_index(x, -1, n), y, z, site, n, site_count)) +
                   density(multisite_index(periodic_index(x, 1, n), y, z, site, n, site_count)) +
                   density(multisite_index(x, periodic_index(y, -1, n), z, site, n, site_count)) +
                   density(multisite_index(x, periodic_index(y, 1, n), z, site, n, site_count)) +
                   density(multisite_index(x, y, z - 1, site, n, site_count)) +
                   density(multisite_index(x, y, z + 1, site, n, site_count)) -
                   6.0 * bulk) /
                  bulk;
              correlation_term = site_correlation_weight(site) * neighbour_excess;
            }
            const double site_potential = site_charge(site) * potential;
            const double argument = -request.rism_reference_electrostatic_scale * site_potential * site_potential +
                                    correlation_term;
            const double bounded = argument < -50.0 ? -50.0 : (argument > 50.0 ? 50.0 : argument);
            const double ratio = hnc_closure
                                     ? Kokkos::exp(bounded)
                                     : (bounded < 0.0 ? Kokkos::exp(bounded) : 1.0 + bounded);
            const double target = bulk * (ratio > 0.0 ? ratio : 0.0);
            next(k) = (1.0 - mixing) * density(k) + mixing * target;
          });
    };
    if (tile.interior_z > 2) update(2, tile.interior_z);
    if (residual_in_flight) {
      MPI_Wait(&residual_request, MPI_STATUS_IGNORE);
      residual_in_flight = false;
      if (global_residual < request.convergence_threshold) {
        finish_halo(halo, density, 0, (tile.interior_z + 1) * site_plane,
                    execution_space);
        break;
      }
    }
    finish_halo(halo, density, 0, (tile.interior_z + 1) * site_plane, execution_space);
    update(1, 2);
    if (tile.interior_z > 1) update(tile.interior_z, tile.interior_z + 1);

    double local_residual = 0.0;
    Kokkos::parallel_reduce(
        "libsolvent::mpi_multisite_rism_residual",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(site_plane, (tile.interior_z + 1) * site_plane),
        KOKKOS_LAMBDA(const std::size_t k, double& value) {
          value = Kokkos::max(value, Kokkos::abs(next(k) - density(k)));
        },
        Kokkos::Max<double>(local_residual));
    std::swap(density, next);
    ++iterations;
    execution_space.fence();
    pending_local_residual = local_residual;
    MPI_Iallreduce(&pending_local_residual, &global_residual, 1, MPI_DOUBLE, MPI_MAX,
                   MPI_COMM_WORLD, &residual_request);
    residual_in_flight = true;
    if (iter + 1 == request.max_iterations) {
      MPI_Wait(&residual_request, MPI_STATUS_IGNORE);
      residual_in_flight = false;
      break;
    }
  }

  double local_energy = 0.0;
  Kokkos::parallel_reduce(
      "libsolvent::mpi_multisite_rism_energy",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<std::size_t>>(site_plane, (tile.interior_z + 1) * site_plane),
      KOKKOS_LAMBDA(const std::size_t k, double& value) {
        const std::size_t site = k % site_count;
        value += 0.5 * (density(k) - site_bulk(site)) * h * h * h;
      },
      local_energy);
  execution_space.fence();
  double energy = 0.0;
  MPI_Allreduce(&local_energy, &energy, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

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
        "MPI Kokkos multisite host density mirror allocation failed on a rank");
  const bool output_representable = tile.interior_z == 0 ||
      site_plane <= maximum / tile.interior_z;
  const std::size_t output_size = output_representable
      ? site_plane * tile.interior_z : 0;
  int output_layout_status = output_representable && output_size <= maximum ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &output_layout_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!output_layout_status)
    throw std::length_error(
        "MPI Kokkos multisite density export exceeds the addressable range");
  std::vector<double> local_density;
  bool output_allocated = true;
  try { local_density.resize(output_size); }
  catch (...) { output_allocated = false; }
  int output_status = output_allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &output_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!output_status)
    throw std::runtime_error(
        "MPI Kokkos multisite density export allocation failed on a rank");
  for (std::size_t site = 0; site < site_count; ++site) {
    for (std::size_t z = 0; z < tile.interior_z; ++z) {
      for (std::size_t y = 0; y < n; ++y) {
        for (std::size_t x = 0; x < n; ++x) {
          const std::size_t output = site * plane * tile.interior_z + (z * n + y) * n + x;
          local_density[output] = host_density[multisite_index(x, y, z + 1, site, n, site_count)];
        }
      }
    }
  }
  SolvationResult result;
  result.energy = energy;
  result.solvent_density = std::move(local_density);
  result.iterations = iterations;
  result.residual = global_residual;
  result.converged = global_residual < request.convergence_threshold;
  result.global_grid_points = n;
  result.grid_z_begin = tile.global_z_begin;
  result.grid_z_extent = tile.interior_z;
  result.distributed = world > 1;
  result.density_site_count = site_count;
  release_halo(halo);
  return result;
}
} // namespace libsolvent
#endif
