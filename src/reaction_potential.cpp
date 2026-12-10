#include "reaction_potential.hpp"
#include "libsolvent/parallel.hpp"
#include <bit>
#include <cstdint>
#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent::detail {
void reaction_collective_status(bool valid, bool distributed,
                                const char *message) {
  int status = valid ? 1 : 0;
#ifdef LIBSOLVENT_HAS_MPI
  if (distributed)
    MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#else
  (void)distributed;
#endif
  if (!status)
    throw std::runtime_error(message);
}

void agree_reaction_queries(const SolvationRequest &request, bool distributed) {
  // An empty query list has no collective state to agree on.  In particular,
  // an otherwise invalid MPI request should still reach the normal request
  // validator and report its own error when the caller has not initialized
  // MPI; requiring MPI here would mask that contract with a reaction-sampling
  // startup error.
  if (request.reaction_potential_points.empty()) return;
  bool finite = true;
  for (const auto &point : request.reaction_potential_points)
    finite = finite && std::isfinite(point.x) && std::isfinite(point.y) &&
             std::isfinite(point.z);
#ifdef LIBSOLVENT_HAS_MPI
  if (distributed) {
    if (!mpi_runtime_initialized())
      throw std::runtime_error("reaction sampling requires active MPI_Init");
    const unsigned long long metadata[2] = {
        request.reaction_potential_points.size(), finite ? 1ull : 0ull};
    unsigned long long smallest[2]{}, largest[2]{};
    MPI_Allreduce(metadata, smallest, 2, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(metadata, largest, 2, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                  MPI_COMM_WORLD);
    if (!smallest[1])
      throw std::invalid_argument(
          "reaction query coordinates must be finite on every rank");
    if (smallest[0] != largest[0])
      throw std::invalid_argument("MPI ranks disagree on reaction query count");
    if (smallest[0] == 0)
      return;
    static_assert(sizeof(double) == sizeof(std::uint64_t) &&
                  std::numeric_limits<double>::is_iec559);
    std::uint64_t hash = UINT64_C(14695981039346656037);
    auto add = [&](double value) {
      hash = (hash ^ (value == 0.0 ? 0 : std::bit_cast<std::uint64_t>(value))) *
             UINT64_C(1099511628211);
    };
    for (const auto &point : request.reaction_potential_points) {
      add(point.x);
      add(point.y);
      add(point.z);
    }
    std::uint64_t minimum = 0, maximum = 0;
    MPI_Allreduce(&hash, &minimum, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&hash, &maximum, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
    if (minimum != maximum)
      throw std::invalid_argument(
          "MPI ranks disagree on reaction query coordinates or order");
  }
#else
  (void)distributed;
#endif
  if (!finite)
    throw std::invalid_argument("reaction query coordinates must be finite");
}

void reduce_reaction_samples(std::vector<double> &samples, bool distributed) {
#ifdef LIBSOLVENT_HAS_MPI
  if (distributed)
    for (std::size_t begin = 0; begin < samples.size();) {
      const int count = static_cast<int>(
          std::min<std::size_t>(samples.size() - begin, 65536));
      MPI_Allreduce(MPI_IN_PLACE, samples.data() + begin, count, MPI_DOUBLE,
                    MPI_SUM, MPI_COMM_WORLD);
      begin += static_cast<std::size_t>(count);
    }
#else
  (void)distributed;
#endif
  for (double value : samples)
    if (!std::isfinite(value))
      throw std::runtime_error("global reaction potential overflow");
}

std::vector<double> sample_continuum_reaction_potential(
    const SolvationRequest &request, const std::vector<SurfacePoint> &surface,
    const std::vector<double> &coefficients, std::size_t begin, double scale,
    bool distributed) {
  const auto &queries = request.reaction_potential_points;
  if (queries.empty())
    return {};
  bool valid = begin <= surface.size() &&
               coefficients.size() <= surface.size() - begin &&
               std::isfinite(scale);
  for (double value : coefficients)
    if (!std::isfinite(value * scale))
      valid = false;
  reaction_collective_status(valid, distributed,
                             "invalid local reaction surface coefficients");
#ifdef LIBSOLVENT_HAS_KOKKOS
  const bool device_enabled = use_kokkos(request.parallel);
  Kokkos::View<ReactionCharge *> sources;
#endif
  valid = true;
  try {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (device_enabled) {
      sources = Kokkos::View<ReactionCharge *>("reaction_surface_sources",
                                               coefficients.size());
      auto host = Kokkos::create_mirror_view(sources);
      for (std::size_t i = 0; i < coefficients.size(); ++i) {
        const auto &point = surface[begin + i].position;
        host(i) = {point.x, point.y, point.z, scale * coefficients[i]};
      }
      Kokkos::deep_copy(sources, host);
      Kokkos::fence("reaction surface upload complete");
    }
#endif
  } catch (...) {
    valid = false;
  }
  // Host and device ranks enter the same source-preparation status phase.
  // A failed upload must be observed before either sampling implementation
  // reaches its sampling-status or result-reduction collective.
  reaction_collective_status(valid, distributed,
                             "reaction surface preparation failed on a rank");
#ifdef LIBSOLVENT_HAS_KOKKOS
  if (device_enabled) {
    return sample_device_reaction_potential(
        queries, coefficients.size(),
        KOKKOS_LAMBDA(std::size_t i) { return sources(i); }, 1e-8, distributed);
  }
#endif
  return sample_cpu_reaction_potential(
      queries, coefficients.size(),
      [&](std::size_t i) {
        const auto &point = surface[begin + i].position;
        return ReactionCharge{point.x, point.y, point.z,
                              scale * coefficients[i]};
      },
      1e-8, distributed);
}
} // namespace libsolvent::detail
