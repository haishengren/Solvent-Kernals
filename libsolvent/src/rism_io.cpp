#include "libsolvent/rism_io.hpp"
#include "libsolvent/parallel.hpp"
#include "libsolvent/partition.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent {
namespace {

std::vector<double> load_pair_values(
    const std::string& path, std::size_t site_count, std::size_t grid_points) {
  if (site_count == 0) {
    throw std::invalid_argument(
        "RISM kernel files require at least one site");
  }
  if (grid_points == 0) {
    throw std::invalid_argument(
        "RISM pair-kernel files require grid_points greater than zero");
  }
  if (site_count > std::numeric_limits<std::size_t>::max() / site_count) {
    throw std::length_error("RISM pair-kernel site count overflows size range");
  }
  const std::size_t pair_count = site_count * site_count;
  if (grid_points > std::numeric_limits<std::size_t>::max() / grid_points ||
      grid_points * grid_points >
          std::numeric_limits<std::size_t>::max() / grid_points) {
    throw std::length_error("RISM pair-kernel grid size overflows size range");
  }
  const std::size_t grid_volume = grid_points * grid_points * grid_points;
  if (pair_count > std::numeric_limits<std::size_t>::max() / grid_volume) {
    throw std::length_error("RISM pair-kernel value count overflows size range");
  }
  const std::size_t expected = pair_count * grid_volume;

  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("cannot open RISM pair-kernel file: " + path);
  }
  std::vector<double> values;
  values.reserve(expected);
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(stream, line)) {
    ++line_number;
    const auto comment = line.find('#');
    if (comment != std::string::npos) line.erase(comment);
    std::istringstream fields(line);
    double value = 0.0;
    while (fields >> value) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("non-finite RISM pair-kernel value at line " +
                                    std::to_string(line_number));
      }
      if (values.size() == expected) {
        throw std::invalid_argument(
            "RISM pair-kernel file contains more values than expected");
      }
      values.push_back(value);
    }
    if (fields.fail() && !fields.eof()) {
      throw std::invalid_argument("invalid RISM pair-kernel token at line " +
                                  std::to_string(line_number));
    }
  }
  if (values.size() != expected) {
    throw std::invalid_argument(
        "RISM pair-kernel file contains " + std::to_string(values.size()) +
        " values; expected " + std::to_string(expected));
  }
  return values;
}
} // namespace

std::vector<double> load_rism_site_convolution_kernels(
    const std::string& path, std::size_t site_count, std::size_t grid_points) {
  if (site_count < 2)
    throw std::invalid_argument("RISM pair-kernel files require at least two sites");
  return load_pair_values(path, site_count, grid_points);
}

std::vector<double> load_rism_bulk_susceptibility(
    const std::string& path, std::size_t site_count, std::size_t grid_points) {
  if (grid_points < 4)
    throw std::invalid_argument("OZ susceptibility files require grid_points at least four");
  return load_pair_values(path, site_count, grid_points);
}

#ifdef LIBSOLVENT_HAS_MPI
namespace {
void collective_valid(bool valid, const char *message) {
  int status = valid ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!status)
    throw std::runtime_error(message);
}

void broadcast_bytes(char *values, std::size_t size, int root) {
  constexpr std::size_t chunk = 65536;
  for (std::size_t offset = 0; offset < size;) {
    const int count = static_cast<int>(std::min(chunk, size - offset));
    MPI_Bcast(values + offset, count, MPI_CHAR, root, MPI_COMM_WORLD);
    offset += static_cast<std::size_t>(count);
  }
}

void broadcast_error_or_throw(int read_status, std::string &error, int root) {
  MPI_Bcast(&read_status, 1, MPI_INT, root, MPI_COMM_WORLD);
  if (read_status)
    return;
  unsigned long long length =
      static_cast<unsigned long long>(error.size());
  MPI_Bcast(&length, 1, MPI_UNSIGNED_LONG_LONG, root, MPI_COMM_WORLD);
  bool allocated =
      length <= static_cast<unsigned long long>(std::string{}.max_size());
  if (allocated && error.size() != static_cast<std::size_t>(length)) {
    try {
      error.resize(static_cast<std::size_t>(length));
    } catch (...) {
      allocated = false;
    }
  }
  int allocation_status = allocated ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &allocation_status, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  if (!allocation_status)
    throw std::length_error(
        "RISM susceptibility error message cannot be allocated on every rank");
  if (length != 0)
    broadcast_bytes(error.data(), static_cast<std::size_t>(length), root);
  throw std::runtime_error("root RISM susceptibility load failed: " + error);
}

void send_values(const double *values, std::size_t size, int destination) {
  constexpr std::size_t chunk = 65536;
  for (std::size_t offset = 0; offset < size;) {
    const int count = static_cast<int>(std::min(chunk, size - offset));
    MPI_Send(values + offset, count, MPI_DOUBLE, destination, 731,
             MPI_COMM_WORLD);
    offset += static_cast<std::size_t>(count);
  }
}

void receive_values(double *values, std::size_t size, int root) {
  constexpr std::size_t chunk = 65536;
  for (std::size_t offset = 0; offset < size;) {
    const int count = static_cast<int>(std::min(chunk, size - offset));
    MPI_Recv(values + offset, count, MPI_DOUBLE, root, 731, MPI_COMM_WORLD,
             MPI_STATUS_IGNORE);
    offset += static_cast<std::size_t>(count);
  }
}
} // namespace

DistributedRismBulkSusceptibility load_rism_bulk_susceptibility_mpi(
    const std::string& path, std::size_t site_count, std::size_t grid_points,
    int root) {
  if (!mpi_runtime_initialized())
    throw std::runtime_error(
        "collective RISM susceptibility loading requires active MPI_Init");
  int rank = 0, world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  int smallest_root = 0, largest_root = 0;
  MPI_Allreduce(&root, &smallest_root, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&root, &largest_root, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (smallest_root != largest_root || root < 0 || root >= world)
    throw std::invalid_argument(
        "RISM susceptibility ranks must agree on a valid root");
  static_assert(sizeof(std::size_t) <= sizeof(unsigned long long));
  const unsigned long long requested[2] = {
      static_cast<unsigned long long>(site_count),
      static_cast<unsigned long long>(grid_points)};
  unsigned long long minimum[2]{}, maximum[2]{};
  MPI_Allreduce(requested, minimum, 2, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(requested, maximum, 2, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                MPI_COMM_WORLD);
  if (minimum[0] != maximum[0] || minimum[1] != maximum[1])
    throw std::invalid_argument(
        "RISM susceptibility ranks disagree on site count or grid points");
  if (site_count == 0 || grid_points < 4 ||
      static_cast<std::size_t>(world) > grid_points)
    throw std::invalid_argument(
        "distributed RISM susceptibility requires sites, grid_points >= 4, "
        "and no more ranks than z planes");
  const auto tile = partition_z_slab(grid_points, 0, rank, world);
  if (site_count > std::numeric_limits<std::size_t>::max() / site_count ||
      grid_points > std::numeric_limits<std::size_t>::max() / grid_points ||
      grid_points * grid_points >
          std::numeric_limits<std::size_t>::max() / grid_points)
    throw std::length_error("distributed RISM susceptibility dimensions overflow");
  const std::size_t pairs = site_count * site_count;
  const std::size_t plane = grid_points * grid_points;
  const std::size_t global_cells = plane * grid_points;
  if (pairs > std::numeric_limits<std::size_t>::max() / global_cells)
    throw std::length_error("distributed RISM susceptibility size overflows");
  if (pairs > std::numeric_limits<std::size_t>::max() /
                  (tile.interior_z * plane))
    throw std::length_error("local RISM susceptibility size overflows");
  const std::size_t local_values = pairs * tile.interior_z * plane;

  std::vector<double> complete;
  std::string error;
  int read_status = 1;
  if (rank == root) {
    try {
      complete = load_rism_bulk_susceptibility(path, site_count, grid_points);
    } catch (const std::exception &failure) {
      read_status = 0;
      error = failure.what();
    } catch (...) {
      read_status = 0;
      error = "unknown error reading RISM susceptibility";
    }
  }
  broadcast_error_or_throw(read_status, error, root);
  bool valid = true;
  try {
    if (rank == root && complete.size() != pairs * global_cells)
      throw std::invalid_argument(
          "root RISM susceptibility loader returned an unexpected size");
    if (local_values > std::vector<double>{}.max_size())
      throw std::length_error("local RISM susceptibility exceeds vector range");
  } catch (...) {
    valid = false;
  }
  collective_valid(valid,
                   "distributed RISM susceptibility allocation or shape failed");

  DistributedRismBulkSusceptibility result;
  result.site_count = site_count;
  result.grid_points = grid_points;
  result.z_begin = tile.global_z_begin;
  result.z_extent = tile.interior_z;
  valid = true;
  try {
    result.values.resize(local_values);
  } catch (...) {
    valid = false;
  }
  collective_valid(valid,
                   "distributed RISM susceptibility local allocation failed");
  if (rank == root) {
    for (int destination = 0; destination < world; ++destination) {
      const auto destination_tile =
          partition_z_slab(grid_points, 0, destination, world);
      if (destination == root) {
        for (std::size_t pair = 0; pair < pairs; ++pair)
          for (std::size_t z = 0; z < destination_tile.interior_z; ++z) {
            const std::size_t source_offset =
                pair * global_cells +
                (destination_tile.global_z_begin + z) * plane;
            const std::size_t target_offset = pair * destination_tile.interior_z * plane +
                                              z * plane;
            std::copy_n(complete.data() + source_offset, plane,
                        result.values.data() + target_offset);
          }
      } else {
        for (std::size_t pair = 0; pair < pairs; ++pair)
          for (std::size_t z = 0; z < destination_tile.interior_z; ++z) {
            const std::size_t source_offset =
                pair * global_cells +
                (destination_tile.global_z_begin + z) * plane;
            send_values(complete.data() + source_offset, plane, destination);
          }
      }
    }
  } else {
    receive_values(result.values.data(), result.values.size(), root);
  }
  return result;
}
#else
DistributedRismBulkSusceptibility load_rism_bulk_susceptibility_mpi(
    const std::string&, std::size_t, std::size_t, int) {
  throw std::runtime_error(
      "collective RISM susceptibility loading requires an MPI-enabled build");
}
#endif

template <typename Response>
void install_rism_bulk_susceptibility_local(
    SolventParameters& solvent, Response&& response) {
  if (response.site_count == 0 || response.grid_points < 4 ||
      response.z_extent == 0 ||
      response.z_begin > response.grid_points - response.z_extent)
    throw std::invalid_argument(
        "invalid distributed RISM susceptibility metadata");
  if (response.grid_points >
      std::numeric_limits<std::size_t>::max() / response.grid_points)
    throw std::length_error("distributed RISM susceptibility grid overflows");
  const std::size_t plane = response.grid_points * response.grid_points;
  if (response.z_extent > std::numeric_limits<std::size_t>::max() / plane)
    throw std::length_error("distributed RISM susceptibility slab overflows");
  const std::size_t slab_cells = response.z_extent * plane;
  if (response.site_count > std::numeric_limits<std::size_t>::max() /
                               response.site_count ||
      response.site_count * response.site_count >
          std::numeric_limits<std::size_t>::max() / slab_cells)
    throw std::length_error("distributed RISM susceptibility dimensions overflow");
  const std::size_t expected = response.site_count * response.site_count *
                               response.z_extent * plane;
  if (response.values.size() != expected)
    throw std::invalid_argument(
        "distributed RISM susceptibility value count does not match metadata");
  solvent.rism_bulk_susceptibility_local =
      std::forward<Response>(response).values;
  // Keep the old complete response until the local assignment succeeds, so
  // an allocation failure leaves the caller's request unchanged.
  solvent.rism_bulk_susceptibility.clear();
  solvent.rism_bulk_susceptibility_local_z_begin = response.z_begin;
  solvent.rism_bulk_susceptibility_local_z_extent = response.z_extent;
}

void apply_rism_bulk_susceptibility_local(
    SolventParameters& solvent,
    const DistributedRismBulkSusceptibility& response) {
  install_rism_bulk_susceptibility_local(solvent, response);
}

void apply_rism_bulk_susceptibility_local(
    SolventParameters& solvent,
    DistributedRismBulkSusceptibility&& response) {
  install_rism_bulk_susceptibility_local(solvent, std::move(response));
}

}  // namespace libsolvent
