#include "libsolvent/partition.hpp"
#include "libsolvent/parallel.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent {
namespace {

// Weight ratios are rational numbers whose numerator/denominator may span
// the entire binary64 exponent range. A small unsigned integer implementation
// avoids overflowing a floating sum or rounding an item count to a double.
// Storage for one sum is bounded by binary64's exponent range plus size_t's
// bits; products of cost and weight sums require twice that bound.
class WeightInteger {
public:
  explicit WeightInteger(std::uint64_t value = 0) {
    if (value != 0) {
      words_.push_back(static_cast<std::uint32_t>(value));
      if (value >> 32) words_.push_back(static_cast<std::uint32_t>(value >> 32));
    }
  }
  void shift(std::size_t bits) {
    if (words_.empty() || bits == 0) return;
    const std::size_t whole = bits / 32;
    const unsigned partial = static_cast<unsigned>(bits % 32);
    const std::size_t extra = whole + (partial != 0 ? 1 : 0);
    if (extra > words_.max_size() - words_.size())
      throw std::length_error("weighted partition integer exceeds addressable storage");
    std::vector<std::uint32_t> shifted(words_.size() + extra);
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < words_.size(); ++i) {
      const std::uint64_t value = (static_cast<std::uint64_t>(words_[i]) << partial) | carry;
      shifted[i + whole] = static_cast<std::uint32_t>(value);
      carry = value >> 32;
    }
    if (partial != 0) shifted[words_.size() + whole] = static_cast<std::uint32_t>(carry);
    words_ = std::move(shifted);
    trim();
  }
  void add(const WeightInteger& other) {
    const std::size_t extent = std::max(words_.size(), other.words_.size());
    if (extent == words_.max_size())
      throw std::length_error("weighted partition integer exceeds addressable storage");
    words_.resize(extent + 1);
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < extent; ++i) {
      const std::uint64_t value = static_cast<std::uint64_t>(words_[i]) + carry +
          (i < other.words_.size() ? other.words_[i] : 0);
      words_[i] = static_cast<std::uint32_t>(value);
      carry = value >> 32;
    }
    words_[extent] = static_cast<std::uint32_t>(carry);
    trim();
  }
  WeightInteger multiply(std::size_t factor) const {
    static_assert(std::numeric_limits<std::size_t>::digits <= 64);
    const WeightInteger multiplier(static_cast<std::uint64_t>(factor));
    WeightInteger result;
    if (words_.empty() || multiplier.words_.empty()) return result;
    if (multiplier.words_.size() > result.words_.max_size() - words_.size())
      throw std::length_error("weighted partition integer exceeds addressable storage");
    result.words_.resize(words_.size() + multiplier.words_.size());
    for (std::size_t i = 0; i < words_.size(); ++i) {
      std::uint64_t carry = 0;
      for (std::size_t j = 0; j < multiplier.words_.size(); ++j) {
        const std::uint64_t value = static_cast<std::uint64_t>(words_[i]) *
            multiplier.words_[j] + result.words_[i + j] + carry;
        result.words_[i + j] = static_cast<std::uint32_t>(value);
        carry = value >> 32;
      }
      result.words_[i + multiplier.words_.size()] = static_cast<std::uint32_t>(carry);
    }
    result.trim();
    return result;
  }
  WeightInteger multiply(const WeightInteger& multiplier) const {
    WeightInteger result;
    if (words_.empty() || multiplier.words_.empty()) return result;
    if (multiplier.words_.size() > result.words_.max_size() - words_.size())
      throw std::length_error("weighted partition integer exceeds addressable storage");
    result.words_.resize(words_.size() + multiplier.words_.size());
    for (std::size_t i = 0; i < words_.size(); ++i) {
      std::uint64_t carry = 0;
      for (std::size_t j = 0; j < multiplier.words_.size(); ++j) {
        // A product of two 32-bit words plus one result word and carry
        // fits in uint64_t, including the all-ones case.
        const std::uint64_t value = static_cast<std::uint64_t>(words_[i]) *
            multiplier.words_[j] + result.words_[i + j] + carry;
        result.words_[i + j] = static_cast<std::uint32_t>(value);
        carry = value >> 32;
      }
      result.words_[i + multiplier.words_.size()] = static_cast<std::uint32_t>(carry);
    }
    result.trim();
    return result;
  }
  int compare(const WeightInteger& other) const {
    if (words_.size() != other.words_.size()) return words_.size() < other.words_.size() ? -1 : 1;
    for (std::size_t i = words_.size(); i != 0; --i)
      if (words_[i - 1] != other.words_[i - 1]) return words_[i - 1] < other.words_[i - 1] ? -1 : 1;
    return 0;
  }
  void subtract(const WeightInteger& other) {
    if (compare(other) < 0) throw std::logic_error("weighted partition subtraction underflow");
    std::uint64_t borrow = 0;
    for (std::size_t i = 0; i < words_.size(); ++i) {
      const std::uint64_t subtrahend = borrow + (i < other.words_.size() ? other.words_[i] : 0);
      const std::uint64_t minuend = words_[i];
      words_[i] = static_cast<std::uint32_t>(minuend - subtrahend);
      borrow = minuend < subtrahend ? 1 : 0;
    }
    trim();
  }
  std::size_t divide(const WeightInteger& denominator) {
    std::size_t quotient = 0;
    for (unsigned bit = std::numeric_limits<std::size_t>::digits; bit != 0; --bit) {
      WeightInteger shifted = denominator;
      shifted.shift(bit - 1);
      if (compare(shifted) >= 0) {
        subtract(shifted);
        quotient |= std::size_t{1} << (bit - 1);
      }
    }
    return quotient;
  }
private:
  void trim() { while (!words_.empty() && words_.back() == 0) words_.pop_back(); }
  std::vector<std::uint32_t> words_;
};

struct BinaryWeight {
  std::uint64_t significand;
  int exponent;
};

BinaryWeight binary_weight(double value) {
  static_assert(sizeof(double) == sizeof(std::uint64_t) &&
                std::numeric_limits<double>::is_iec559 &&
                std::numeric_limits<double>::digits == 53,
                "weighted partition requires IEEE binary64 weights");
  const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  const std::uint64_t fraction = bits & ((std::uint64_t{1} << 52) - 1);
  const unsigned exponent = static_cast<unsigned>((bits >> 52) & 0x7ff);
  return exponent == 0 ? BinaryWeight{fraction, -1074} :
      BinaryWeight{fraction | (std::uint64_t{1} << 52), static_cast<int>(exponent) - 1075};
}

} // namespace
GridTile partition_z_slab(std::size_t grid_points, std::size_t halo, int rank, int world_size) {
  if (world_size <= 0 || rank < 0 || rank >= world_size) throw std::invalid_argument("rank must be in [0, world_size)");
  const auto world = static_cast<std::size_t>(world_size);
  if (world > grid_points && grid_points != 0) throw std::invalid_argument("world_size cannot exceed grid_points for z-slab decomposition");
  const auto process = static_cast<std::size_t>(rank);
  const std::size_t base = grid_points / world;
  const std::size_t remainder = grid_points % world;
  const std::size_t interior = base + (process < remainder ? 1 : 0);
  const std::size_t begin = process * base + std::min(process, remainder);
  return {begin, interior, halo, grid_points};
}

RangeTile partition_range(std::size_t item_count, int rank, int world_size) {
  if (world_size <= 0 || rank < 0 || rank >= world_size) {
    throw std::invalid_argument("rank must be in [0, world_size)");
  }
  const auto world = static_cast<std::size_t>(world_size);
  const auto process = static_cast<std::size_t>(rank);
  const std::size_t base = item_count / world;
  const std::size_t remainder = item_count % world;
  const std::size_t count = base + (process < remainder ? 1 : 0);
  const std::size_t begin = process * base + std::min(process, remainder);
  return {begin, count};
}

std::vector<RangeTile> partition_weighted_ranges(
    std::size_t item_count, const std::vector<double>& rank_weights) {
  if (rank_weights.empty()) throw std::invalid_argument("weighted partition requires at least one rank");
  const std::size_t world = rank_weights.size();
  if (world > std::vector<RangeTile>().max_size())
    throw std::length_error("weighted partition rank count exceeds addressable storage");
  bool positive = false;
  bool equal = rank_weights.front() > 0.0;
  int minimum_exponent = std::numeric_limits<int>::max();
  for (double weight : rank_weights) {
    if (!std::isfinite(weight) || weight < 0.0)
      throw std::invalid_argument("weighted partition weights must be finite and nonnegative");
    equal = equal && weight == rank_weights.front();
    if (weight > 0.0) {
      positive = true;
      minimum_exponent = std::min(minimum_exponent, binary_weight(weight).exponent);
    }
  }
  if (!positive) throw std::invalid_argument("weighted partition requires a positive weight");
  std::vector<RangeTile> tiles(world);
  if (equal) {
    const std::size_t base = item_count / world;
    const std::size_t remainder = item_count % world;
    for (std::size_t rank = 0; rank < world; ++rank)
      tiles[rank] = {rank * base + std::min(rank, remainder), base + (rank < remainder ? 1 : 0)};
    return tiles;
  }
  if (item_count == 0) return tiles;
  auto integer_weight = [&](double weight) {
    const BinaryWeight binary = binary_weight(weight);
    WeightInteger integer(binary.significand);
    if (binary.significand != 0) integer.shift(static_cast<std::size_t>(binary.exponent - minimum_exponent));
    return integer;
  };
  WeightInteger total;
  for (double weight : rank_weights) total.add(integer_weight(weight));
  struct Remainder { std::size_t rank; WeightInteger value; };
  if (world > std::vector<Remainder>().max_size())
    throw std::length_error("weighted partition rank count exceeds addressable storage");
  std::vector<Remainder> remainders;
  remainders.reserve(world);
  std::size_t assigned = 0;
  for (std::size_t rank = 0; rank < world; ++rank) {
    WeightInteger numerator = integer_weight(rank_weights[rank]).multiply(item_count);
    const std::size_t count = numerator.divide(total);
    if (count > item_count - assigned) throw std::logic_error("weighted partition count overflow");
    tiles[rank].count = count;
    assigned += count;
    remainders.push_back({rank, std::move(numerator)});
  }
  std::sort(remainders.begin(), remainders.end(), [](const Remainder& left, const Remainder& right) {
    const int comparison = left.value.compare(right.value);
    return comparison != 0 ? comparison > 0 : left.rank < right.rank;
  });
  const std::size_t remaining = item_count - assigned;
  if (remaining > remainders.size()) throw std::logic_error("weighted partition remainder overflow");
  for (std::size_t i = 0; i < remaining; ++i) ++tiles[remainders[i].rank].count;
  std::size_t begin = 0;
  for (auto& tile : tiles) {
    tile.begin = begin;
    if (tile.count > item_count - begin) throw std::logic_error("weighted partition range overflow");
    begin += tile.count;
  }
  if (begin != item_count) throw std::logic_error("weighted partition does not cover its input");
  return tiles;
}

std::vector<RangeTile> partition_weighted_cost_ranges(
    const std::vector<double>& item_costs, const std::vector<double>& rank_weights) {
  if (rank_weights.empty())
    throw std::invalid_argument("cost-weighted partition requires at least one rank");
  const std::size_t world = rank_weights.size();
  if (world > std::vector<RangeTile>().max_size())
    throw std::length_error("cost-weighted partition rank count exceeds addressable storage");
  bool positive_weight = false;
  std::size_t last_positive_rank = 0;
  int minimum_weight_exponent = std::numeric_limits<int>::max();
  for (std::size_t rank = 0; rank < world; ++rank) {
    const double weight = rank_weights[rank];
    if (!std::isfinite(weight) || weight < 0.0)
      throw std::invalid_argument("cost-weighted partition weights must be finite and nonnegative");
    if (weight > 0.0) {
      positive_weight = true;
      last_positive_rank = rank;
      minimum_weight_exponent = std::min(minimum_weight_exponent, binary_weight(weight).exponent);
    }
  }
  if (!positive_weight)
    throw std::invalid_argument("cost-weighted partition requires a positive weight");
  int minimum_cost_exponent = std::numeric_limits<int>::max();
  for (double cost : item_costs) {
    if (!std::isfinite(cost) || cost <= 0.0)
      throw std::invalid_argument("cost-weighted partition item costs must be finite and positive");
    minimum_cost_exponent = std::min(minimum_cost_exponent, binary_weight(cost).exponent);
  }
  std::vector<RangeTile> tiles(world);
  if (item_costs.empty()) return tiles;
  auto integer_value = [](double value, int minimum_exponent) {
    const BinaryWeight binary = binary_weight(value);
    WeightInteger integer(binary.significand);
    if (binary.significand != 0)
      integer.shift(static_cast<std::size_t>(binary.exponent - minimum_exponent));
    return integer;
  };
  WeightInteger total_cost, total_weight;
  for (double cost : item_costs)
    total_cost.add(integer_value(cost, minimum_cost_exponent));
  for (double weight : rank_weights)
    total_weight.add(integer_value(weight, minimum_weight_exponent));

  // Compare P_j * total_weight against total_cost * cumulative_weight.
  // Costs and weights may use different integer scales: both cancel exactly.
  // Positive costs make scaled prefixes strictly increasing. Targets never
  // decrease, so only the two prefixes around the current target are needed.
  WeightInteger cumulative_weight, previous_prefix, current_prefix;
  std::size_t upper_index = 0;
  std::size_t begin = 0;
  const std::size_t item_count = item_costs.size();
  for (std::size_t rank = 0; rank < world; ++rank) {
    if (rank_weights[rank] == 0.0) {
      tiles[rank] = {begin, 0};
      continue;
    }
    cumulative_weight.add(integer_value(rank_weights[rank], minimum_weight_exponent));
    std::size_t cut = item_count;
    if (rank != last_positive_rank) {
      const WeightInteger target = total_cost.multiply(cumulative_weight);
      while (upper_index < item_count && current_prefix.compare(target) < 0) {
        previous_prefix = current_prefix;
        current_prefix.add(integer_value(item_costs[upper_index], minimum_cost_exponent)
                               .multiply(total_weight));
        ++upper_index;
      }
      const int comparison = current_prefix.compare(target);
      if (comparison < 0)
        throw std::logic_error("cost-weighted partition target exceeds the full cost prefix");
      cut = upper_index;
      if (comparison != 0 && upper_index != 0) {
        WeightInteger lower_distance = target;
        lower_distance.subtract(previous_prefix);
        WeightInteger upper_distance = current_prefix;
        upper_distance.subtract(target);
        if (lower_distance.compare(upper_distance) <= 0) --cut;
      }
    }
    // Nearest-prefix cuts are monotone, including repeated empty ownership.
    if (cut < begin || cut > item_count)
      throw std::logic_error("cost-weighted partition has nonmonotone cuts");
    tiles[rank] = {begin, cut - begin};
    begin = cut;
  }
  if (begin != item_count)
    throw std::logic_error("cost-weighted partition does not cover its input");
  return tiles;
}

WeightedRangePartition partition_mpi_weighted_range(
    std::size_t item_count, double local_weight) {
#ifdef LIBSOLVENT_HAS_MPI
  if (!mpi_runtime_initialized())
    throw std::runtime_error("weighted MPI partition requires active MPI_Init");
  static_assert(sizeof(std::size_t) <= sizeof(unsigned long long));
  WeightedRangePartition result;
  MPI_Comm_rank(MPI_COMM_WORLD, &result.rank);
  MPI_Comm_size(MPI_COMM_WORLD, &result.world_size);
  const auto extent = static_cast<std::size_t>(result.world_size);
  const unsigned long long global_count = static_cast<unsigned long long>(item_count);
  unsigned long long minimum = 0, maximum = 0;
  MPI_Allreduce(&global_count, &minimum, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&global_count, &maximum, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
  if (minimum != maximum)
    throw std::invalid_argument("weighted MPI ranks disagree on the global item count");
  int weight_valid = std::isfinite(local_weight) && local_weight >= 0.0 ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &weight_valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!weight_valid)
    throw std::invalid_argument("weighted MPI rank weights must be finite and nonnegative");
  auto local_phase = [&](const char* message, auto&& function) {
    int valid = 1;
    try { std::forward<decltype(function)>(function)(); }
    catch (...) { valid = 0; }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!valid) throw std::runtime_error(message);
  };
  std::vector<unsigned long long> counts, offsets;
  local_phase("weighted MPI partition metadata allocation failed on a rank", [&] {
    if (extent > result.rank_weights.max_size() || extent > result.tiles.max_size() ||
        extent > counts.max_size())
      throw std::length_error("weighted MPI rank count exceeds addressable storage");
    result.rank_weights.resize(extent);
    result.tiles.resize(extent);
    counts.resize(extent);
    offsets.resize(extent);
  });
  MPI_Allgather(&local_weight, 1, MPI_DOUBLE, result.rank_weights.data(), 1,
                MPI_DOUBLE, MPI_COMM_WORLD);
  local_phase("weighted MPI root apportionment failed", [&] {
    if (result.rank != 0) return;
    result.tiles = partition_weighted_ranges(item_count, result.rank_weights);
    for (std::size_t rank = 0; rank < extent; ++rank) {
      counts[rank] = static_cast<unsigned long long>(result.tiles[rank].count);
      offsets[rank] = static_cast<unsigned long long>(result.tiles[rank].begin);
    }
  });
  MPI_Bcast(counts.data(), result.world_size, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  MPI_Bcast(offsets.data(), result.world_size, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  local_phase("weighted MPI partition metadata is invalid on a rank", [&] {
    std::size_t begin = 0;
    for (std::size_t rank = 0; rank < extent; ++rank) {
      if (counts[rank] > std::numeric_limits<std::size_t>::max() ||
          offsets[rank] > std::numeric_limits<std::size_t>::max() ||
          offsets[rank] != begin || counts[rank] > item_count - begin ||
          (result.rank_weights[rank] == 0.0 && counts[rank] != 0))
        throw std::logic_error("weighted MPI partition has invalid ranges");
      result.tiles[rank] = {begin, static_cast<std::size_t>(counts[rank])};
      begin += result.tiles[rank].count;
    }
    if (begin != item_count)
      throw std::logic_error("weighted MPI partition does not cover its input");
  });
  return result;
#else
  (void)item_count;
  (void)local_weight;
  throw std::runtime_error("weighted MPI partition is not supported; distribute complete requests in the host");
#endif
}

WeightedRangePartition partition_mpi_weighted_cost_range(
    std::size_t item_count, const std::vector<double>& root_item_costs,
    double local_weight) {
#ifdef LIBSOLVENT_HAS_MPI
  if (!mpi_runtime_initialized())
    throw std::runtime_error("cost-weighted MPI partition requires active MPI_Init");
  static_assert(sizeof(std::size_t) <= sizeof(unsigned long long));
  WeightedRangePartition result;
  MPI_Comm_rank(MPI_COMM_WORLD, &result.rank);
  MPI_Comm_size(MPI_COMM_WORLD, &result.world_size);
  const auto extent = static_cast<std::size_t>(result.world_size);
  const unsigned long long global_count = static_cast<unsigned long long>(item_count);
  unsigned long long minimum = 0, maximum = 0;
  MPI_Allreduce(&global_count, &minimum, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&global_count, &maximum, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
  if (minimum != maximum)
    throw std::invalid_argument("cost-weighted MPI ranks disagree on the global item count");
  int weight_valid = std::isfinite(local_weight) && local_weight >= 0.0 ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &weight_valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!weight_valid)
    throw std::invalid_argument("cost-weighted MPI rank weights must be finite and nonnegative");
  int positive_weight = local_weight > 0.0 ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &positive_weight, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (!positive_weight)
    throw std::invalid_argument("cost-weighted MPI partition requires a positive weight");
  auto local_phase = [&](const char* message, auto&& function) {
    int valid = 1;
    try { std::forward<decltype(function)>(function)(); }
    catch (...) { valid = 0; }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!valid) throw std::runtime_error(message);
  };
  std::vector<unsigned long long> counts, offsets;
  local_phase("cost-weighted MPI partition metadata allocation failed on a rank", [&] {
    if (extent > result.rank_weights.max_size() || extent > result.tiles.max_size() ||
        extent > counts.max_size() || extent > offsets.max_size())
      throw std::length_error("cost-weighted MPI rank count exceeds addressable storage");
    result.rank_weights.resize(extent);
    result.tiles.resize(extent);
    counts.resize(extent);
    offsets.resize(extent);
  });
  MPI_Allgather(&local_weight, 1, MPI_DOUBLE, result.rank_weights.data(), 1,
                MPI_DOUBLE, MPI_COMM_WORLD);
  local_phase("cost-weighted MPI root partition preparation failed", [&] {
    if (result.rank != 0) return;
    if (root_item_costs.size() != item_count)
      throw std::invalid_argument("cost-weighted MPI root cost count differs from item_count");
    result.tiles = partition_weighted_cost_ranges(root_item_costs, result.rank_weights);
    for (std::size_t rank = 0; rank < extent; ++rank) {
      counts[rank] = static_cast<unsigned long long>(result.tiles[rank].count);
      offsets[rank] = static_cast<unsigned long long>(result.tiles[rank].begin);
    }
  });
  MPI_Bcast(counts.data(), result.world_size, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  MPI_Bcast(offsets.data(), result.world_size, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
  local_phase("cost-weighted MPI partition metadata is invalid on a rank", [&] {
    std::size_t begin = 0;
    for (std::size_t rank = 0; rank < extent; ++rank) {
      if (counts[rank] > std::numeric_limits<std::size_t>::max() ||
          offsets[rank] > std::numeric_limits<std::size_t>::max() ||
          offsets[rank] != begin || counts[rank] > item_count - begin ||
          (result.rank_weights[rank] == 0.0 && counts[rank] != 0))
        throw std::logic_error("cost-weighted MPI partition has invalid ranges");
      result.tiles[rank] = {begin, static_cast<std::size_t>(counts[rank])};
      begin += result.tiles[rank].count;
    }
    if (begin != item_count)
      throw std::logic_error("cost-weighted MPI partition does not cover its input");
  });
  return result;
#else
  (void)item_count;
  (void)root_item_costs;
  (void)local_weight;
  throw std::runtime_error("cost-weighted MPI partition is not supported; distribute complete requests in the host");
#endif
}
} // namespace libsolvent
