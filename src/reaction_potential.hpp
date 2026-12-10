#pragma once

#include "libsolvent/geometry.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace libsolvent::detail {
// Query coordinates are fixed for all geometry displacements inside one
// derivative request. MPI RISM Hessians can therefore reuse the successful
// startup agreement instead of hashing the same query list for every solve.
inline thread_local bool reaction_queries_agreed = false;

class ReactionQueryAgreementScope final {
  bool previous_;

public:
  explicit ReactionQueryAgreementScope(bool agreed)
      : previous_(reaction_queries_agreed) {
    reaction_queries_agreed = agreed;
  }
  ~ReactionQueryAgreementScope() { reaction_queries_agreed = previous_; }
};

struct ReactionCharge {
  double x, y, z, charge;
};

void agree_reaction_queries(const SolvationRequest &request, bool distributed);
void reaction_collective_status(bool valid, bool distributed,
                                const char *message);
void reduce_reaction_samples(std::vector<double> &samples, bool distributed);

// Coefficients are local integrated charges, already symmetrized when needed.
// scale includes the half-response and finite-dielectric correction; ke is
// applied by the sampling kernel. No global surface-charge vector is gathered.
std::vector<double> sample_continuum_reaction_potential(
    const SolvationRequest &request, const std::vector<SurfacePoint> &surface,
    const std::vector<double> &coefficients, std::size_t begin, double scale,
    bool distributed);

template <class SourceAt>
std::vector<double>
sample_cpu_reaction_potential(const std::vector<Vec3> &queries,
                              std::size_t source_count, SourceAt source_at,
                              double floor, bool distributed) {
  std::vector<double> result;
  bool valid = true;
  try {
    result.resize(queries.size());
    for (std::size_t q = 0; q < queries.size(); ++q) {
      double value = 0.0;
      for (std::size_t s = 0; s < source_count; ++s) {
        const auto source = source_at(s);
        const double radius = std::max(
            floor, std::hypot(queries[q].x - source.x, queries[q].y - source.y,
                              queries[q].z - source.z));
        value += 14.3996454784255 * source.charge / radius;
      }
      result[q] = value;
      if (!std::isfinite(value))
        valid = false;
    }
  } catch (const std::exception &) {
    valid = false;
  }
  reaction_collective_status(valid, distributed,
                             "reaction potential sampling failed on a rank");
  reduce_reaction_samples(result, distributed);
  return result;
}

#ifdef LIBSOLVENT_HAS_KOKKOS
template <class SourceAt>
std::vector<double>
sample_device_reaction_potential(const std::vector<Vec3> &queries,
                                 std::size_t source_count, SourceAt source_at,
                                 double floor, bool distributed,
                                 Kokkos::DefaultExecutionSpace execution = {}) {
  using Exec = Kokkos::DefaultExecutionSpace;
  using Teams = Kokkos::TeamPolicy<Exec, Kokkos::IndexType<std::size_t>>;
  using Team = typename Teams::member_type;
  std::vector<double> result;
  bool valid = true;
  try {
    // Split even a small query list across teams so a single SCF sample does
    // not restrict a large source cloud to one GPU block. No atomic sums.
    const std::size_t tiles = std::max<std::size_t>(
        1, std::min<std::size_t>(256, source_count / 4096 +
                                          (source_count % 4096 != 0)));
    const std::size_t chunk =
        source_count / tiles + (source_count % tiles != 0);
    // The partial buffer has one entry per query and source tile.  Check the
    // product before constructing the Kokkos view; otherwise a very large
    // request could wrap the allocation size while the team kernels still use
    // the unwrapped query/tile indices.
    if (tiles != 0 && queries.size() >
                          std::numeric_limits<std::size_t>::max() / tiles)
      throw std::length_error(
          "reaction potential partial buffer exceeds the addressable range");
    const std::size_t query_tiles = queries.size() * tiles;
    if (queries.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max()) / tiles)
      throw std::length_error(
          "reaction potential team count exceeds the Kokkos range");
    Kokkos::View<double *[3], Kokkos::LayoutRight> points("reaction_queries",
                                                          queries.size());
    auto host_points = Kokkos::create_mirror_view(points);
    for (std::size_t i = 0; i < queries.size(); ++i) {
      host_points(i, 0) = queries[i].x;
      host_points(i, 1) = queries[i].y;
      host_points(i, 2) = queries[i].z;
    }
    Kokkos::deep_copy(execution, points, host_points);
    Kokkos::View<double *> samples("reaction_samples", queries.size());
    Kokkos::View<double *> partial("reaction_sample_partial",
                                   query_tiles);
    Kokkos::parallel_for(
        "sample_reaction_potential",
        Teams(execution, query_tiles, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Team &team) {
          const std::size_t block = team.league_rank(), q = block / tiles,
                            first = (block % tiles) * chunk,
                            last =
                                first > source_count
                                    ? first
                                    : first + Kokkos::min(chunk,
                                                          source_count - first);
          double value = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, first, last),
              [&](std::size_t s, double &sum) {
                const auto source = source_at(s);
                const double radius = Kokkos::fmax(
                    floor, Kokkos::hypot(Kokkos::hypot(points(q, 0) - source.x,
                                                       points(q, 1) - source.y),
                                         points(q, 2) - source.z));
                sum += 14.3996454784255 * source.charge / radius;
              },
              value);
          Kokkos::single(Kokkos::PerTeam(team),
                         [&] { partial(block) = value; });
        });
    Kokkos::parallel_for(
        "combine_reaction_potential",
        Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>(
            execution, 0, queries.size()),
        KOKKOS_LAMBDA(std::size_t q) {
          double value = 0.0;
          for (std::size_t tile = 0; tile < tiles; ++tile)
            value += partial(q * tiles + tile);
          samples(q) = value;
        });
    execution.fence("reaction potential sampling complete");
    auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), samples);
    result.resize(queries.size());
    for (std::size_t i = 0; i < queries.size(); ++i) {
      result[i] = host(i);
      if (!std::isfinite(result[i]))
        valid = false;
    }
  } catch (const std::exception &) {
    valid = false;
  }
  reaction_collective_status(
      valid, distributed,
      "device reaction potential sampling failed on a rank");
  reduce_reaction_samples(result, distributed);
  return result;
}
#endif
} // namespace libsolvent::detail
