#pragma once
#include <cstddef>
#include <vector>

namespace libsolvent {

struct GridTile {
  std::size_t global_z_begin{0};
  std::size_t interior_z{0};
  std::size_t halo{0};
  std::size_t grid_points{0};
};

struct RangeTile {
  std::size_t begin{0};
  std::size_t count{0};
};

// Balanced z-slab decomposition. The first `grid_points % world_size` ranks
// receive one additional interior plane; this keeps work imbalance at one plane.
GridTile partition_z_slab(std::size_t grid_points, std::size_t halo, int rank, int world_size);

// Balanced contiguous range decomposition for independent surface or batch
// work. Unlike z-slabs, empty ranges are allowed when there are more ranks
// than work items.
RangeTile partition_range(std::size_t item_count, int rank, int world_size);

// Contiguous ranges apportioned in proportion to finite nonnegative weights.
// At least one weight must be positive; a zero weight receives an empty range.
// Largest remainders receive the remaining items, with rank order breaking
// ties. Equal positive weights preserve partition_range's balanced ranges.
// Counts use exact binary-double ratios, including item counts beyond 2^53.
std::vector<RangeTile> partition_weighted_ranges(
    std::size_t item_count, const std::vector<double>& rank_weights);

// Contiguous, indivisible items with finite positive cost estimates. Each cut
// is the cost prefix nearest the corresponding cumulative rank-weight fraction;
// exact ties select the lower item index. This is a cumulative-cost heuristic,
// not a minimax load partition. Weights must be finite and nonnegative, with at
// least one positive weight. Zero weights always receive empty ranges; positive
// weights may also receive empty ranges. The last positive rank covers the tail.
// Empty costs are allowed after weight validation. Costs and weights use their
// exact binary64 ratios without floating accumulation; equal weights do not
// select partition_range's item-count balancing. Prefix search advances once
// through the items, using O(items + ranks) exact-integer operations.
std::vector<RangeTile> partition_weighted_cost_ranges(
    const std::vector<double>& item_costs, const std::vector<double>& rank_weights);

struct WeightedRangePartition {
  int rank{0};
  int world_size{1};
  std::vector<double> rank_weights;
  std::vector<RangeTile> tiles;
};

// Collective over active MPI_COMM_WORLD. Rank weights may differ; item_count
// must agree. Rank zero computes the exact apportionment and broadcasts typed
// offsets/counts, so ranks with different CPU architectures use identical rows.
// Throws when MPI is unavailable or inactive. All local preparation is guarded
// before communication so a local failure cannot leave a peer in a collective.
WeightedRangePartition partition_mpi_weighted_range(
    std::size_t item_count, double local_weight);

// Collective over active MPI_COMM_WORLD, using the cumulative-cost heuristic
// above. item_count must agree; only rank zero's root_item_costs is read and must
// have that length. Other ranks may supply an empty or ignored cost vector.
// Rank zero alone prepares exact cost prefixes and the authoritative schedule;
// typed offsets/counts are broadcast so heterogeneous ranks use identical items.
// All local allocation, root preparation and received-range validation are
// guarded by collective status checks. Throws when MPI is unavailable/inactive.
WeightedRangePartition partition_mpi_weighted_cost_range(
    std::size_t item_count, const std::vector<double>& root_item_costs,
    double local_weight);

} // namespace libsolvent
