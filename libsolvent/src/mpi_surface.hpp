#pragma once

#include "libsolvent/geometry.hpp"
#include "libsolvent/parallel.hpp"
#include "libsolvent/partition.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent::detail {

struct SharedSurfaceRange {
  std::vector<SurfacePoint> points;
  std::size_t global_begin{0};
  std::size_t global_size{0};
};

// Construct once on rank 0 and transmit typed fields, rather than raw struct
// bytes. This preserves the same tessellation across x86/ARM math libraries
// and does not depend on SurfacePoint's ABI, padding, or host byte order.
template<class Builder>
std::vector<SurfacePoint> build_shared_surface(bool distributed, Builder build,
    std::size_t maximum_points = std::vector<SurfacePoint>().max_size()) {
  if (!distributed) return build();
#ifdef LIBSOLVENT_HAS_MPI
  if (!mpi_runtime_initialized())
    throw std::runtime_error("shared surface construction requires active MPI_Init");
  int rank = 0, world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &world);
  if (world == 1) return build();
  std::vector<SurfacePoint> surface;
  std::array<char, 4097> error{};
  int success = 1;
  if (rank == 0) {
    try { surface = build(); }
    catch (const std::exception& exception) {
      success = 0; std::strncpy(error.data(), exception.what(), error.size()-1);
    }
    catch (...) { success = 0; std::strcpy(error.data(), "unknown geometry construction error"); }
  }
  MPI_Bcast(&success, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (!success) {
    // Keep the diagnostic bounded and make every rank exit the same phase.
    int length = rank == 0 ? static_cast<int>(std::strlen(error.data())) : 0;
    MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(error.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
    throw std::runtime_error(std::string("MPI root surface construction failed: ") + error.data());
  }
  static_assert(sizeof(std::size_t) <= sizeof(unsigned long long));
  unsigned long long transmitted_size = surface.size();
  MPI_Bcast(&transmitted_size, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  int representable = transmitted_size <= std::numeric_limits<std::size_t>::max() &&
                      transmitted_size <= maximum_points &&
                      transmitted_size <= surface.max_size();
  MPI_Allreduce(MPI_IN_PLACE, &representable, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!representable) throw std::length_error("MPI shared surface exceeds a rank's supported size range");
  const std::size_t total = static_cast<std::size_t>(transmitted_size);
  constexpr std::size_t block_size = 8192;
  const std::size_t capacity = std::min(total, block_size);
  std::vector<double> fields;
  std::vector<unsigned long long> owners;
  int allocated = 1;
  try {
    if (rank != 0) surface.resize(total);
    fields.resize(7*capacity); owners.resize(capacity);
  } catch (const std::exception&) { allocated = 0; }
  MPI_Allreduce(MPI_IN_PLACE, &allocated, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!allocated) throw std::runtime_error("MPI shared surface allocation failed on a rank");
  int valid_owners = 1;
  for (std::size_t begin = 0; begin < total;) {
    const std::size_t count = std::min(block_size, total-begin);
    if (rank == 0) {
      for (std::size_t i = 0; i < count; ++i) {
        const auto& point = surface[begin+i];
        fields[7*i] = point.position.x; fields[7*i+1] = point.position.y; fields[7*i+2] = point.position.z;
        fields[7*i+3] = point.normal.x; fields[7*i+4] = point.normal.y; fields[7*i+5] = point.normal.z;
        fields[7*i+6] = point.area; owners[i] = point.atom_index;
      }
    }
    MPI_Bcast(fields.data(), static_cast<int>(7*count), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(owners.data(), static_cast<int>(count), MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    for (std::size_t i = 0; i < count; ++i) {
      if (owners[i] > std::numeric_limits<std::size_t>::max()) { valid_owners = 0; continue; }
      if (rank != 0) {
        surface[begin+i] = {{fields[7*i], fields[7*i+1], fields[7*i+2]},
                           {fields[7*i+3], fields[7*i+4], fields[7*i+5]}, fields[7*i+6],
                           static_cast<std::size_t>(owners[i])};
      }
    }
    begin += count;
  }
  MPI_Allreduce(MPI_IN_PLACE, &valid_owners, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!valid_owners) throw std::length_error("MPI surface owner exceeds a rank's index range");
  return surface;
#else
  (void)maximum_points;
  throw std::runtime_error("shared surface construction is not supported; distribute complete requests in the host");
#endif
}

// Construct a shared surface on rank 0 and distribute only each rank's
// contiguous tessera range.  SurfaceChargeApproximation and SMD CDS use
// independent rows, so retaining the complete surface on every rank only
// increases memory pressure.  MatrixFree deliberately uses build_shared_surface
// because its boundary operator evaluates interactions with every tessera.
template<class Builder>
SharedSurfaceRange build_shared_surface_range(
    bool distributed, Builder build,
    std::size_t maximum_points = std::vector<SurfacePoint>().max_size()) {
  if (!distributed) {
    auto points = build();
    const auto total = points.size();
    return {std::move(points), 0, total};
  }
#ifdef LIBSOLVENT_HAS_MPI
  if (!mpi_runtime_initialized())
    throw std::runtime_error("shared surface construction requires active MPI_Init");
  int rank = 0, world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  if (world == 1) {
    auto points = build();
    const auto total = points.size();
    return {std::move(points), 0, total};
  }

  std::vector<SurfacePoint> complete;
  std::array<char, 4097> error{};
  int success = 1;
  if (rank == 0) {
    try {
      complete = build();
    } catch (const std::exception& exception) {
      success = 0;
      std::strncpy(error.data(), exception.what(), error.size() - 1);
    } catch (...) {
      success = 0;
      std::strcpy(error.data(), "unknown geometry construction error");
    }
  }
  MPI_Bcast(&success, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (!success) {
    int length = rank == 0 ? static_cast<int>(std::strlen(error.data())) : 0;
    MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(error.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
    throw std::runtime_error(std::string("MPI root surface construction failed: ") +
                             error.data());
  }

  static_assert(sizeof(std::size_t) <= sizeof(unsigned long long));
  unsigned long long transmitted_size = complete.size();
  MPI_Bcast(&transmitted_size, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  int representable = transmitted_size <= std::numeric_limits<std::size_t>::max() &&
                      transmitted_size <= maximum_points &&
                      transmitted_size <= std::vector<SurfacePoint>().max_size();
  MPI_Allreduce(MPI_IN_PLACE, &representable, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!representable)
    throw std::length_error(
        "MPI shared surface exceeds a rank's supported size range");
  const std::size_t total = static_cast<std::size_t>(transmitted_size);
  const auto tile = partition_range(total, rank, world);
  constexpr std::size_t block_size = 8192;
  const std::size_t capacity = std::min(total, block_size);
  std::vector<double> fields;
  std::vector<unsigned long long> owners;
  SharedSurfaceRange result;
  result.global_begin = tile.begin;
  result.global_size = total;
  int allocated = 1;
  try {
    result.points.resize(tile.count);
    fields.resize(7 * capacity);
    owners.resize(capacity);
  } catch (...) {
    allocated = 0;
  }
  MPI_Allreduce(MPI_IN_PLACE, &allocated, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!allocated)
    throw std::runtime_error("MPI shared surface range allocation failed on a rank");

  auto pack = [&](std::size_t begin, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      const auto& point = complete[begin + i];
      fields[7 * i] = point.position.x;
      fields[7 * i + 1] = point.position.y;
      fields[7 * i + 2] = point.position.z;
      fields[7 * i + 3] = point.normal.x;
      fields[7 * i + 4] = point.normal.y;
      fields[7 * i + 5] = point.normal.z;
      fields[7 * i + 6] = point.area;
      owners[i] = point.atom_index;
    }
  };
  auto unpack = [&](std::size_t begin, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      result.points[begin + i] = {
          {fields[7 * i], fields[7 * i + 1], fields[7 * i + 2]},
          {fields[7 * i + 3], fields[7 * i + 4], fields[7 * i + 5]},
          fields[7 * i + 6], static_cast<std::size_t>(owners[i])};
    }
  };

  int valid_owners = 1;
  for (int destination = 0; destination < world; ++destination) {
    const auto destination_tile = partition_range(total, destination, world);
    if (destination == 0) {
      if (rank == 0) {
        for (std::size_t begin = 0; begin < destination_tile.count;) {
          const std::size_t count = std::min(
              block_size, destination_tile.count - begin);
          pack(destination_tile.begin + begin, count);
          unpack(begin, count);
          begin += count;
        }
      }
      continue;
    }
    if (rank == 0) {
      for (std::size_t begin = 0; begin < destination_tile.count;) {
        const std::size_t count = std::min(
            block_size, destination_tile.count - begin);
        pack(destination_tile.begin + begin, count);
        MPI_Send(fields.data(), static_cast<int>(7 * count), MPI_DOUBLE,
                 destination, 0, MPI_COMM_WORLD);
        MPI_Send(owners.data(), static_cast<int>(count), MPI_UNSIGNED_LONG_LONG,
                 destination, 1, MPI_COMM_WORLD);
        begin += count;
      }
    } else if (rank == destination) {
      for (std::size_t begin = 0; begin < tile.count;) {
        const std::size_t count = std::min(block_size, tile.count - begin);
        MPI_Recv(fields.data(), static_cast<int>(7 * count), MPI_DOUBLE, 0, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(owners.data(), static_cast<int>(count), MPI_UNSIGNED_LONG_LONG,
                 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (std::size_t i = 0; i < count; ++i)
          if (owners[i] > std::numeric_limits<std::size_t>::max())
            valid_owners = 0;
        unpack(begin, count);
        begin += count;
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &valid_owners, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!valid_owners)
    throw std::length_error("MPI surface owner exceeds a rank's index range");
  return result;
#else
  (void)maximum_points;
  throw std::runtime_error("shared surface construction is not supported; distribute complete requests in the host");
#endif
}

} // namespace libsolvent::detail
