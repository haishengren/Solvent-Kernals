#pragma once

#include "libsolvent/parallel.hpp"
#include "libsolvent/partition.hpp"
#include "libsolvent/types.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#endif
#ifdef LIBSOLVENT_HAS_MPI
#include <mpi.h>
#endif

namespace libsolvent::detail {
#ifdef LIBSOLVENT_HAS_KOKKOS
using BoundaryDeviceVector = Kokkos::View<double*, Kokkos::LayoutLeft>;
using BoundaryDevicePolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace,
                                                Kokkos::IndexType<std::size_t>>;
#endif

inline bool boundary_distributed_request(const SolvationRequest& request) {
  return request.parallel.backend == ParallelBackend::MPI ||
         (request.parallel.backend == ParallelBackend::Auto && mpi_runtime_initialized());
}

class BoundaryDistribution {
public:
  BoundaryDistribution(const SolvationRequest& request, std::size_t global_size)
      : global_size_(global_size), tile_{0, global_size}, distributed_(boundary_distributed_request(request)),
        record_timings_(request.parallel.record_continuum_timings) {
    timings_.enabled = record_timings_;
    if (!distributed_) {
      tiles_.push_back(tile_);
      rank_weights_.push_back(1.0);
      return;
    }
#ifdef LIBSOLVENT_HAS_MPI
    if (!mpi_runtime_initialized()) throw std::runtime_error("matrix-free MPI solve requires active MPI_Init");
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_); MPI_Comm_size(MPI_COMM_WORLD, &world_);
    const unsigned long long config[7] = {global_size, request.continuum_iteration.restart,
        request.continuum_iteration.max_iterations, static_cast<unsigned>(request.model),
        static_cast<unsigned>(request.derivatives), static_cast<unsigned>(request.smd_radii_mode),
        request.solvent.smd_parameterized ? 1ull : 0ull};
    unsigned long long smallest[7]{}, largest[7]{};
    {
      LocalTimer timer(record_timings_, timings_.status_mpi_seconds);
      MPI_Allreduce(config, smallest, 7, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
      MPI_Allreduce(config, largest, 7, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    }
    for (int i = 0; i < 7; ++i)
      if (smallest[i] != largest[i]) throw std::invalid_argument("matrix-free MPI ranks disagree on solver dimensions or control");
    const double parameters[5] = {request.solvent.dielectric, request.solvent.cosmo_dielectric_offset,
        request.continuum_iteration.relative_tolerance, request.solvent.smd_hbond_acidity,
        request.solvent.smd_probe_radius};
    double minimum[5]{}, maximum[5]{};
    {
      LocalTimer timer(record_timings_, timings_.status_mpi_seconds);
      MPI_Allreduce(parameters, minimum, 5, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
      MPI_Allreduce(parameters, maximum, 5, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }
    for (int i = 0; i < 5; ++i)
      if (minimum[i] != maximum[i]) throw std::invalid_argument("matrix-free MPI ranks disagree on dielectric parameters or tolerance");
    if (global_size > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::length_error("matrix-free MPI surface exceeds the Allgatherv int range");
    // Each rank supplies its own throughput weight. Only root computes the
    // apportionment; typed broadcasts fix the exact row boundaries for all
    // CPU architectures and execution spaces in this communicator.
    // The resolver owns its setup/collectives outside this distribution's
    // categories. Do not classify its whole elapsed time as an MPI phase.
    auto partition = partition_mpi_weighted_range(global_size,
        request.parallel.continuum_rank_weight);
    tiles_ = std::move(partition.tiles);
    rank_weights_ = std::move(partition.rank_weights);
    tile_ = tiles_[static_cast<std::size_t>(rank_)];
    bool partition_allocated = true;
    try {
      counts_.resize(world_); offsets_.resize(world_);
      for (int r = 0; r < world_; ++r) {
        const auto part = tiles_[static_cast<std::size_t>(r)];
        counts_[r] = static_cast<int>(part.count);
        offsets_[r] = static_cast<int>(part.begin);
      }
    } catch (...) {
      partition_allocated = false;
    }
    int partition_status = partition_allocated ? 1 : 0;
    {
      LocalTimer timer(record_timings_, timings_.status_mpi_seconds);
      MPI_Allreduce(MPI_IN_PLACE, &partition_status, 1, MPI_INT, MPI_MIN,
                    MPI_COMM_WORLD);
    }
    if (!partition_status)
      throw std::runtime_error(
          "matrix-free MPI partition metadata allocation failed on a rank");
    // Matrix-free GMRES applies the dense boundary operator many times. Keep
    // one host gather buffer per rank instead of allocating a full global
    // vector for every Arnoldi matvec. Synchronize this allocation before any
    // rank enters the next MPI collective, so a memory failure cannot strand
    // the other ranks inside Allgatherv.
    bool scratch_allocated = true;
    try {
      global_scratch_.resize(global_size_);
    } catch (...) {
      scratch_allocated = false;
    }
    int allocation_status = scratch_allocated ? 1 : 0;
    {
      LocalTimer timer(record_timings_, timings_.status_mpi_seconds);
      MPI_Allreduce(MPI_IN_PLACE, &allocation_status, 1, MPI_INT, MPI_MIN,
                    MPI_COMM_WORLD);
    }
    if (!allocation_status)
      throw std::runtime_error(
          "matrix-free MPI gather buffer allocation failed on a rank");
#else
    throw std::runtime_error("matrix-free MPI solve is not supported; distribute complete requests in the host");
#endif
  }
  std::size_t global_size() const { return global_size_; }
  RangeTile tile() const { return tile_; }
  RangeTile tile(int rank) const {
    if (rank < 0 || static_cast<std::size_t>(rank) >= tiles_.size())
      throw std::out_of_range("matrix-free boundary rank is outside its communicator");
    return tiles_[static_cast<std::size_t>(rank)];
  }
  const std::vector<RangeTile>& tiles() const { return tiles_; }
  const std::vector<double>& rank_weights() const { return rank_weights_; }
  int rank() const { return rank_; }
  int world() const { return world_; }
  bool distributed() const { return distributed_; }
  bool root() const { return rank_ == 0; }
  const ContinuumTimings& timings() const noexcept { return timings_; }
  // Call inside the local portion of phase(), so the following status
  // collective does not enter the compute category. The caller fences its
  // asynchronous device work before returning from function.
  template<class Function>
  void measure_operator(Function&& function) const {
    if (record_timings_) increment(timings_.operator_applications);
    LocalTimer timer(record_timings_, timings_.operator_compute_seconds);
    std::forward<Function>(function)();
  }
  // Only wrap local preparation/completion. A function that enters MPI must
  // synchronize its own local stages instead of being caught as one phase.
  template<class Function>
  void phase(const char* message, Function&& function) const {
    if (!distributed_) {
      std::forward<Function>(function)();
      return;
    }
    bool valid = true;
    try { std::forward<Function>(function)(); }
    catch (...) { valid = false; }
    require_all(valid, message);
  }
  double maximum(double value) const {
#ifdef LIBSOLVENT_HAS_MPI
    if (world_ > 1) {
      LocalTimer timer(record_timings_, timings_.reduction_mpi_seconds);
      MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }
#endif
    return value;
  }
  void broadcast_scalar(double& value) const {
#ifdef LIBSOLVENT_HAS_MPI
    if (world_ > 1) {
      LocalTimer timer(record_timings_, timings_.broadcast_mpi_seconds);
      MPI_Bcast(&value, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
#else
    (void)value;
#endif
  }
#ifdef LIBSOLVENT_HAS_KOKKOS
  BoundaryDeviceVector gather_device(BoundaryDeviceVector local, BoundaryDeviceVector global,
      decltype(Kokkos::create_mirror_view(local)) host_local,
      decltype(Kokkos::create_mirror_view(global)) host_global, bool direct) const {
    phase("matrix-free vector gather preparation failed on a rank", [&] {
      LocalTimer timer(record_timings_, timings_.gather_prepare_seconds);
      if (local.extent(0) != tile_.count || global.extent(0) != global_size_ ||
          host_local.extent(0) != tile_.count || host_global.extent(0) != global_size_)
        throw std::invalid_argument("matrix-free device vector has the wrong size");
      if (world_ > 1 && !direct) Kokkos::deep_copy(host_local, local);
      Kokkos::fence("pcm GMRES before vector gather");
    });
#ifdef LIBSOLVENT_HAS_MPI
    if (world_ > 1) {
      if (record_timings_) increment(timings_.vector_gathers);
      LocalTimer timer(record_timings_, timings_.gather_mpi_seconds);
      if (direct) {
        MPI_Allgatherv(local.data(), static_cast<int>(tile_.count), MPI_DOUBLE,
                       global.data(), counts_.data(), offsets_.data(), MPI_DOUBLE, MPI_COMM_WORLD);
      } else {
        MPI_Allgatherv(host_local.data(), static_cast<int>(tile_.count), MPI_DOUBLE,
                       host_global.data(), counts_.data(), offsets_.data(), MPI_DOUBLE, MPI_COMM_WORLD);
      }
    }
#else
    (void)host_local; (void)host_global; (void)direct;
#endif
    phase("matrix-free vector gather completion failed on a rank", [&] {
      LocalTimer timer(record_timings_, timings_.gather_complete_seconds);
      if (world_ > 1 && !direct) Kokkos::deep_copy(global, host_global);
      Kokkos::fence("pcm GMRES after vector gather");
    });
    return world_ > 1 ? global : local;
  }
#endif
  void broadcast(std::vector<double>& values) const {
#ifdef LIBSOLVENT_HAS_MPI
    if (world_ > 1) {
      for (std::size_t begin = 0; begin < values.size();) {
        const int count = static_cast<int>(std::min(values.size()-begin,
            static_cast<std::size_t>(std::numeric_limits<int>::max())));
        {
          LocalTimer timer(record_timings_, timings_.broadcast_mpi_seconds);
          MPI_Bcast(values.data()+begin, count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
        begin += static_cast<std::size_t>(count);
      }
    }
#else
    (void)values;
#endif
  }
  void require_all(bool condition, const char* message) const {
    int valid = condition ? 1 : 0;
#ifdef LIBSOLVENT_HAS_MPI
    if (world_ > 1) {
      LocalTimer timer(record_timings_, timings_.status_mpi_seconds);
      MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    }
#endif
    if (!valid) throw std::runtime_error(message);
  }
  void sum(std::vector<double>& values) const {
#ifdef LIBSOLVENT_HAS_MPI
    if (world_ > 1) {
      for (std::size_t begin = 0; begin < values.size();) {
        const int count = static_cast<int>(std::min(values.size()-begin,
            static_cast<std::size_t>(std::numeric_limits<int>::max())));
        {
          LocalTimer timer(record_timings_, timings_.reduction_mpi_seconds);
          MPI_Allreduce(MPI_IN_PLACE, values.data()+begin, count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        }
        begin += static_cast<std::size_t>(count);
      }
    }
#else
    (void)values;
#endif
  }
  double sum(double value) const {
#ifdef LIBSOLVENT_HAS_MPI
    if (world_ > 1) {
      LocalTimer timer(record_timings_, timings_.reduction_mpi_seconds);
      MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
#endif
    return value;
  }
  template<class LocalNorm>
  double norm_local(LocalNorm&& compute) const {
    double local = 0.0;
    phase("matrix-free local vector norm failed on a rank", [&] {
      local = std::forward<LocalNorm>(compute)();
      if (!std::isfinite(local) || local < 0.0)
        throw std::runtime_error("matrix-free solve encountered a non-finite vector norm");
    });
    const double scale = maximum(local);
    if (scale == 0.0) return 0.0;
    const double ratio = local/scale;
    double result = scale * std::sqrt(sum(ratio*ratio));
    broadcast_scalar(result);
    if (!std::isfinite(result)) throw std::runtime_error("matrix-free global vector norm overflow");
    return result;
  }
  double norm(const std::vector<double>& values) const {
    return norm_local([&] {
      double local = 0.0;
      for (double value : values) local = std::hypot(local, value);
      return local;
    });
  }
  const std::vector<double>& gather(const std::vector<double>& local) const {
    phase("matrix-free vector gather preparation failed on a rank", [&] {
      LocalTimer timer(record_timings_, timings_.gather_prepare_seconds);
      if (local.size() != tile_.count)
        throw std::invalid_argument("matrix-free local vector has the wrong size");
    });
#ifdef LIBSOLVENT_HAS_MPI
    if (world_ > 1) {
      if (record_timings_) increment(timings_.vector_gathers);
      LocalTimer timer(record_timings_, timings_.gather_mpi_seconds);
      MPI_Allgatherv(local.data(), static_cast<int>(local.size()), MPI_DOUBLE,
                     global_scratch_.data(), counts_.data(), offsets_.data(), MPI_DOUBLE,
                     MPI_COMM_WORLD);
    }
#endif
    // Match device staging completion even when the host needs no copy.
    // The host path has no local copy/fence to time; its status collective
    // remains accounted independently by require_all().
    phase("matrix-free vector gather completion failed on a rank", [] {});
    return world_ > 1 ? global_scratch_ : local;
  }
private:
  class LocalTimer {
    using Clock = std::chrono::steady_clock;
    double* destination_;
    Clock::time_point start_{};
  public:
    LocalTimer(bool enabled, double& destination) noexcept
        : destination_(enabled ? &destination : nullptr) {
      if (destination_) start_ = Clock::now();
    }
    LocalTimer(const LocalTimer&) = delete;
    LocalTimer& operator=(const LocalTimer&) = delete;
    ~LocalTimer() noexcept {
      if (destination_)
        *destination_ += std::chrono::duration<double>(Clock::now()-start_).count();
    }
  };
  static void increment(std::size_t& count) noexcept {
    if (count != std::numeric_limits<std::size_t>::max()) ++count;
  }
  std::size_t global_size_;
  RangeTile tile_;
  bool distributed_;
  bool record_timings_;
  int world_{1};
  int rank_{0};
  std::vector<RangeTile> tiles_;
  std::vector<double> rank_weights_;
#ifdef LIBSOLVENT_HAS_MPI
  std::vector<int> counts_, offsets_;
#endif
  mutable std::vector<double> global_scratch_;
  mutable ContinuumTimings timings_{};
};

struct KrylovResult {
  std::vector<double> solution;
  std::size_t iterations{0};
  double relative_residual{0.0};
};

using MatrixApply = std::function<std::vector<double>(const std::vector<double>&)>;

struct BoundaryKrylovProgress {
  std::size_t iterations{0};
  double relative_residual{0.0};
};

// Host and device policies share this exact control/communication sequence.
// Policy operations are local except apply_solution/apply_basis: Apply owns
// its gather and must guard its local matvec before returning to this core.
template<class Operations, class Distribution>
inline BoundaryKrylovProgress boundary_gmres_core(
    Operations& operations, const ContinuumIterationOptions& options,
    const Distribution& distribution) {
  BoundaryKrylovProgress result;
  const std::size_t n = distribution.tile().count;
  const std::size_t m = std::min({options.restart, options.max_iterations,
                                distribution.global_size()});
  std::vector<double> h, cosine, sine, g, y, projections, column, control;
  distribution.phase("matrix-free GMRES workspace preparation failed on a rank", [&] {
    const auto maximum = std::vector<double>().max_size();
    if (distribution.global_size() != 0 &&
        (m == 0 || m > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
         (n != 0 && m + 1 > maximum / n) || m + 1 > maximum / m))
      throw std::length_error("matrix-free GMRES workspace exceeds the addressable size range");
    operations.allocate(n, m);
    h.resize((m + 1) * m); cosine.resize(m); sine.resize(m);
    g.resize(m + 1); y.resize(m); projections.resize(m);
    column.resize(m + 1); control.resize(5);
  });
  auto finish = [&] {
    distribution.phase("matrix-free GMRES solution export failed on a rank", [&] {
      operations.finish();
    });
    return result;
  };
  if (distribution.global_size() == 0) return finish();
  distribution.phase("matrix-free Jacobi preconditioner has an invalid diagonal", [&] {
    operations.validate_diagonal();
  });
  const double rhs_scale = std::max(operations.rhs_norm(distribution), 1.0e-14);
  const double target = options.relative_tolerance * rhs_scale;
  distribution.phase("matrix-free RHS preconditioning failed on a rank", [&] {
    operations.precondition_rhs();
  });
  const double inner_target = options.relative_tolerance *
      std::max(operations.work_norm(distribution), 1.0e-14);
  auto refresh_residual = [&] {
    operations.apply_solution();
    distribution.phase("matrix-free true residual calculation failed on a rank", [&] {
      operations.subtract_rhs();
    });
    const double value = operations.residual_norm(distribution);
    result.relative_residual = value / rhs_scale;
    return value <= target;
  };
  while (result.iterations < options.max_iterations) {
    if (refresh_residual()) return finish();
    distribution.phase("matrix-free residual preconditioning failed on a rank", [&] {
      operations.precondition_residual();
    });
    const double beta = operations.residual_norm(distribution);
    distribution.phase("matrix-free first Arnoldi vector failed on a rank", [&] {
      if (beta == 0.0) throw std::runtime_error("matrix-free GMRES residual underflow");
      operations.first_basis(beta);
    });
    std::fill(h.begin(), h.end(), 0.0); std::fill(g.begin(), g.end(), 0.0);
    g[0] = beta;
    std::size_t active = 0;
    for (std::size_t j = 0; j < m && result.iterations < options.max_iterations; ++j) {
      operations.apply_basis(j);
      distribution.phase("matrix-free Arnoldi preconditioning failed on a rank", [&] {
        operations.precondition_work();
      });
      const double initial_norm = operations.work_norm(distribution);
      for (int pass = 0; pass < 2; ++pass) {
        distribution.phase("matrix-free Arnoldi projection preparation failed on a rank", [&] {
          projections.resize(j + 1);
          std::fill(projections.begin(), projections.end(), 0.0);
          operations.project(j, projections, distribution.distributed());
          for (double value : projections)
            if (!std::isfinite(value))
              throw std::runtime_error("matrix-free Arnoldi projection is not finite");
        });
        distribution.sum(projections);
        distribution.phase("matrix-free Arnoldi correction failed on a rank", [&] {
          for (std::size_t k = 0; k <= j; ++k) {
            h[k*m+j] += projections[k];
            if (!std::isfinite(h[k*m+j]))
              throw std::runtime_error("matrix-free Arnoldi Gram entry is not finite");
          }
          operations.orthogonalize(j, projections, distribution.distributed());
        });
      }
      const double next_norm = operations.work_norm(distribution);
      h[(j+1)*m+j] = next_norm;
      const bool breakdown = next_norm <= 8.0 * std::numeric_limits<double>::epsilon() * initial_norm;
      distribution.phase("matrix-free Arnoldi control preparation failed on a rank", [&] {
        if (distribution.root()) {
          for (std::size_t k = 0; k < j; ++k) {
            const double first = h[k*m+j], second = h[(k+1)*m+j];
            h[k*m+j] = cosine[k]*first + sine[k]*second;
            h[(k+1)*m+j] = -sine[k]*first + cosine[k]*second;
          }
        }
        column.resize(j + 2);
        for (std::size_t k = 0; k < column.size(); ++k) {
          column[k] = h[k*m+j];
          if (!std::isfinite(column[k]))
            throw std::runtime_error("matrix-free Arnoldi control is not finite");
        }
      });
      distribution.broadcast(column);
      for (std::size_t k = 0; k < column.size(); ++k) h[k*m+j] = column[k];
      const double rho = std::hypot(h[j*m+j], h[(j+1)*m+j]);
      distribution.require_all(std::isfinite(rho) && rho != 0.0,
                               "matrix-free GMRES has a singular Arnoldi factor");
      distribution.phase("matrix-free Givens control preparation failed on a rank", [&] {
        if (distribution.root()) {
          cosine[j] = h[j*m+j] / rho; sine[j] = h[(j+1)*m+j] / rho;
          g[j+1] = -sine[j]*g[j]; g[j] *= cosine[j];
          control[0] = cosine[j]; control[1] = sine[j];
          control[2] = g[j]; control[3] = g[j+1]; control[4] = rho;
          for (double value : control)
            if (!std::isfinite(value))
              throw std::runtime_error("matrix-free Givens control is not finite");
        }
      });
      distribution.broadcast(control);
      cosine[j] = control[0]; sine[j] = control[1]; g[j] = control[2]; g[j+1] = control[3];
      h[j*m+j] = control[4]; h[(j+1)*m+j] = 0.0;
      ++result.iterations; active = j + 1;
      // Do not generate or round an unused vector. Restart at the storage
      // precision floor; only the FP64 original-system residual accepts x.
      if (breakdown || j + 1 == m || result.iterations == options.max_iterations ||
          std::abs(g[j+1]) <= std::max(inner_target, beta*std::numeric_limits<float>::epsilon()))
        break;
      distribution.phase("matrix-free next Arnoldi vector failed on a rank", [&] {
        operations.next_basis(j, next_norm);
      });
    }
    distribution.phase("matrix-free triangular solve failed on a rank", [&] {
      if (distribution.root()) {
        for (std::size_t i = active; i-- > 0;) {
          double value = g[i];
          for (std::size_t j = i + 1; j < active; ++j) value -= h[i*m+j]*y[j];
          y[i] = value / h[i*m+i];
          if (!std::isfinite(y[i]))
            throw std::runtime_error("matrix-free GMRES triangular solve is non-finite");
        }
      }
    });
    distribution.broadcast(y);
    distribution.phase("matrix-free solution update failed on a rank", [&] {
      operations.update_solution(active, y);
    });
  }
  if (refresh_residual()) return finish();
  std::ostringstream message;
  message << "matrix-free GMRES did not converge after " << result.iterations
          << " iterations; true relative residual=" << result.relative_residual;
  throw std::runtime_error(message.str());
}

template<class Apply>
class HostBoundaryKrylovOperations {
  const Apply& apply_;
  const std::vector<double>& rhs_;
  const std::vector<double>& diagonal_;
  std::vector<double> x_, residual_, work_;
  std::vector<std::vector<float>> basis_;
public:
  HostBoundaryKrylovOperations(const Apply& apply,
      const std::vector<double>& rhs, const std::vector<double>& diagonal)
      : apply_(apply), rhs_(rhs), diagonal_(diagonal) {}
  void allocate(std::size_t n, std::size_t m) {
    if (rhs_.size() != n || diagonal_.size() != n)
      throw std::invalid_argument("invalid matrix-free GMRES dimensions");
    x_.resize(n); residual_.resize(n); work_.resize(n);
    basis_.resize(m ? m - 1 : 0);
    for (auto& vector : basis_) vector.resize(n);
  }
  void validate_diagonal() const {
    for (double value : diagonal_)
      if (!std::isfinite(value) || value == 0.0)
        throw std::runtime_error("matrix-free Jacobi preconditioner has an invalid diagonal");
  }
  template<class Distribution> double rhs_norm(const Distribution& d) const { return d.norm(rhs_); }
  template<class Distribution> double work_norm(const Distribution& d) const { return d.norm(work_); }
  template<class Distribution> double residual_norm(const Distribution& d) const { return d.norm(residual_); }
  void precondition_rhs() {
    for (std::size_t i = 0; i < work_.size(); ++i) work_[i] = rhs_[i]/diagonal_[i];
  }
  void apply_solution() { work_ = apply_(x_); }
  void subtract_rhs() {
    if (work_.size() != rhs_.size()) throw std::runtime_error("matrix-free operator output has the wrong size");
    for (std::size_t i = 0; i < work_.size(); ++i) residual_[i] = rhs_[i] - work_[i];
  }
  void precondition_residual() {
    for (std::size_t i = 0; i < residual_.size(); ++i) residual_[i] /= diagonal_[i];
  }
  void first_basis(double beta) {
    // Until the next true-residual check this buffer holds the live FP64
    // vector. Matvec never needs to unpack a column of the saved basis.
    for (double& value : residual_) value /= beta;
  }
  void apply_basis(std::size_t) { work_ = apply_(residual_); }
  void precondition_work() {
    if (work_.size() != rhs_.size()) throw std::runtime_error("matrix-free operator output has the wrong size");
    for (std::size_t i = 0; i < work_.size(); ++i) work_[i] /= diagonal_[i];
  }
  void project(std::size_t j, std::vector<double>& projections, bool distributed) {
    // Preserve Serial host MGS2; MPI host/device policies both use CGS2.
    const auto project_one = [&](const auto& column, double& dot) {
      for (std::size_t i = 0; i < work_.size(); ++i) dot += column[i]*work_[i];
      if (!distributed)
        for (std::size_t i = 0; i < work_.size(); ++i) work_[i] -= dot*column[i];
    };
    for (std::size_t k = 0; k < j; ++k) project_one(basis_[k], projections[k]);
    project_one(residual_, projections[j]);
  }
  void orthogonalize(std::size_t j, const std::vector<double>& projections, bool distributed) {
    if (!distributed) return;
    for (std::size_t k = 0; k < j; ++k)
      for (std::size_t i = 0; i < work_.size(); ++i)
        work_[i] -= projections[k]*basis_[k][i];
    for (std::size_t i = 0; i < work_.size(); ++i)
      work_[i] -= projections[j]*residual_[i];
  }
  void next_basis(std::size_t j, double norm) {
    // Archive only a column that will actually be reused as history.
    for (std::size_t i = 0; i < work_.size(); ++i) {
      basis_[j][i] = static_cast<float>(residual_[i]);
      residual_[i] = work_[i]/norm;
    }
  }
  void update_solution(std::size_t active, const std::vector<double>& y) {
    for (std::size_t j = 0; j + 1 < active; ++j)
      for (std::size_t i = 0; i < x_.size(); ++i) x_[i] += basis_[j][i]*y[j];
    for (std::size_t i = 0; i < x_.size(); ++i) x_[i] += residual_[i]*y[active-1];
  }
  void finish() const {}
  std::vector<double> take_solution() { return std::move(x_); }
};

// Keep a caller's local Apply object intact. Constructing a std::function
// from a capturing lambda before the workspace phase could allocate on only
// a host rank while device ranks have already entered that phase's collective.
template<class Apply>
inline KrylovResult matrix_free_gmres(const Apply& apply,
    const std::vector<double>& rhs, const std::vector<double>& diagonal,
    const ContinuumIterationOptions& options,
    const BoundaryDistribution& distribution) {
  HostBoundaryKrylovOperations<Apply> operations(apply, rhs, diagonal);
  const auto progress = boundary_gmres_core(operations, options, distribution);
  return {operations.take_solution(), progress.iterations, progress.relative_residual};
}

// Preserve the original type-erased entry for callers that already own one.
inline KrylovResult matrix_free_gmres(const MatrixApply& apply,
    const std::vector<double>& rhs, const std::vector<double>& diagonal,
    const ContinuumIterationOptions& options,
    const BoundaryDistribution& distribution) {
  return matrix_free_gmres<MatrixApply>(apply, rhs, diagonal, options, distribution);
}
} // namespace libsolvent::detail
