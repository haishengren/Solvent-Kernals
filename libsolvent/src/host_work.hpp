#pragma once
#include "libsolvent/parallel.hpp"
#include "libsolvent/partition.hpp"
#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <vector>
#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#endif
namespace libsolvent::detail {
struct HostWorkBudget {
  std::size_t capacity{1};
  const char* execution_space{"Serial"};
};

inline HostWorkBudget host_work_budget(const ParallelOptions& options) {
  if (options.threads_per_rank == 0 || options.threads_per_rank < -1)
    throw std::invalid_argument("CDS host thread budget must be -1 or positive");
  if (options.backend == ParallelBackend::Serial || options.deterministic) return {};
#ifdef LIBSOLVENT_HAS_KOKKOS
  if (use_kokkos(options)) {
    return {static_cast<std::size_t>(std::max(1, Kokkos::DefaultHostExecutionSpace().concurrency())),
            Kokkos::DefaultHostExecutionSpace::name()};
  }
#endif
  if (options.threads_per_rank > 1)
    throw std::invalid_argument("parallel CDS requires the host to initialize Kokkos");
  return {};
}

// Each area job owns its result and exception slot. The host-space fence
// completes all jobs before reporting an exception to the caller.
template<class Function>
void execute_host_jobs(const HostWorkBudget& budget, std::size_t jobs, Function&& function) {
  if (jobs == 0) return;
  if (budget.capacity == 1 || jobs == 1) {
    for (std::size_t job = 0; job < jobs; ++job) function(job);
    return;
  }
  if (jobs > budget.capacity)
    throw std::invalid_argument("CDS host jobs exceed the selected thread budget");
  std::vector<std::exception_ptr> failures(jobs);
  auto invoke = [&](std::size_t job) {
    try { function(job); }
    catch (...) { failures[job] = std::current_exception(); }
  };
#ifdef LIBSOLVENT_HAS_KOKKOS
  using Host = Kokkos::DefaultHostExecutionSpace;
  Host host;
  Kokkos::parallel_for("smd_cds_host_jobs",
      Kokkos::RangePolicy<Host, Kokkos::IndexType<std::size_t>>(host, 0, jobs), invoke);
  host.fence("smd_cds_host_jobs_complete");
#else
  throw std::logic_error("parallel CDS requires Kokkos");
#endif
  for (const auto& failure : failures) if (failure) std::rethrow_exception(failure);
}

// Partition indivisible area owners by a positive geometry cost proxy. The
// contiguous ranges and their merge order depend only on costs/job count,
// never completion order. Every selected worker gets at least one owner.
inline std::vector<RangeTile> host_cost_ranges(const std::vector<double>& costs,
    std::size_t owner_begin, std::size_t jobs) {
  if (jobs == 0) {
    if (!costs.empty()) throw std::invalid_argument("CDS owners need a host job");
    return {};
  }
  if (jobs > costs.size()) throw std::invalid_argument("CDS host jobs exceed owner count");
  std::vector<long double> prefix(costs.size() + 1);
  for (std::size_t i = 0; i < costs.size(); ++i) {
    if (!std::isfinite(costs[i]) || costs[i] <= 0)
      throw std::invalid_argument("CDS owner work estimates must be positive and finite");
    prefix[i + 1] = prefix[i] + static_cast<long double>(costs[i]);
    if (!std::isfinite(prefix[i + 1])) throw std::overflow_error("CDS estimated work overflows");
  }
  std::vector<RangeTile> ranges;
  ranges.reserve(jobs);
  std::size_t previous = 0;
  for (std::size_t job = 1; job <= jobs; ++job) {
    std::size_t cut = costs.size();
    if (job < jobs) {
      const long double target = prefix.back() * (static_cast<long double>(job) / jobs);
      auto position = std::lower_bound(prefix.begin(), prefix.end(), target);
      cut = static_cast<std::size_t>(position - prefix.begin());
      if (cut > 0 && target - prefix[cut - 1] <= prefix[cut] - target) --cut;
      cut = std::clamp(cut, previous + 1, costs.size() - (jobs - job));
    }
    ranges.push_back({owner_begin + previous, cut - previous});
    previous = cut;
  }
  return ranges;
}
} // namespace libsolvent::detail
