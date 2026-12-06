#pragma once

#include "rism_oz_internal.hpp"
#include <array>
#include <cmath>
#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace libsolvent::detail {
constexpr std::size_t oz_diis_capacity = 16;
struct OzDiisWeights {
  double value[oz_diis_capacity]{};
};

// Only the small control problem is on the host. Stored residuals are divided
// by their global max norm; the Gram matrix restores relative column scales
// before minimization. This avoids squaring a very large raw defect.
class OzDiisControl {
  RismIterationOptions options_;
  std::size_t count_{0}, head_{0}, since_restart_{0};
  std::array<double, oz_diis_capacity> norms_{};
  std::array<double, oz_diis_capacity * oz_diis_capacity> gram_{};
  double previous_norm_{0.0};
  bool previous_accelerated_{false};

  bool solve(OzDiisWeights &weights) const {
    std::array<double, oz_diis_capacity * oz_diis_capacity> lower{};
    std::array<double, oz_diis_capacity> solution{};
    double reference = 0.0, diagonal_scale = 0.0;
    for (std::size_t i = 0; i < count_; ++i)
      reference = std::max(reference, norms_[i]);
    if (!(reference > 0.0) || !std::isfinite(reference))
      return false;
    for (std::size_t i = 0; i < count_; ++i) {
      const double scale = norms_[i] / reference;
      diagonal_scale = std::max(
          diagonal_scale, gram_[i * oz_diis_capacity + i] * scale * scale);
    }
    if (!(diagonal_scale > 0.0) || !std::isfinite(diagonal_scale))
      return false;
    // Solve (B/diagmax + ridge*I)y=1; alpha=y/(1^T y) is the
    // constrained minimum of alpha^T(B + ridge*diagmax*I)alpha.
    for (std::size_t i = 0; i < count_; ++i)
      for (std::size_t j = 0; j <= i; ++j) {
        double value = gram_[i * oz_diis_capacity + j] / diagonal_scale *
                       (norms_[i] / reference) * (norms_[j] / reference);
        if (i == j)
          value += options_.regularization;
        for (std::size_t k = 0; k < j; ++k)
          value -=
              lower[i * oz_diis_capacity + k] * lower[j * oz_diis_capacity + k];
        if (!std::isfinite(value))
          return false;
        if (i == j) {
          if (value <= 64.0 * std::numeric_limits<double>::epsilon())
            return false;
          lower[i * oz_diis_capacity + j] = std::sqrt(value);
        } else
          lower[i * oz_diis_capacity + j] =
              value / lower[j * oz_diis_capacity + j];
      }
    for (std::size_t i = 0; i < count_; ++i) {
      double value = 1.0;
      for (std::size_t j = 0; j < i; ++j)
        value -= lower[i * oz_diis_capacity + j] * solution[j];
      solution[i] = value / lower[i * oz_diis_capacity + i];
    }
    for (std::size_t i = count_; i-- > 0;) {
      double value = solution[i];
      for (std::size_t j = i + 1; j < count_; ++j)
        value -= lower[j * oz_diis_capacity + i] * solution[j];
      solution[i] = value / lower[i * oz_diis_capacity + i];
    }
    double total = 0.0;
    for (std::size_t i = 0; i < count_; ++i)
      total += solution[i];
    if (!(total > 0.0) || !std::isfinite(total))
      return false;
    double l1 = 0.0;
    for (std::size_t i = 0; i < count_; ++i) {
      weights.value[i] = solution[i] / total;
      if (!std::isfinite(weights.value[i]))
        return false;
      l1 += std::abs(weights.value[i]);
    }
    return std::isfinite(l1) && l1 <= options_.coefficient_limit;
  }

public:
  std::size_t acceleration_steps{0}, history_restarts{0};
  explicit OzDiisControl(RismIterationOptions options = {})
      : options_(options) {}
  bool enabled() const {
    return options_.acceleration == RismAcceleration::DIIS;
  }
  std::size_t capacity() const { return enabled() ? options_.history : 0; }
  std::size_t count() const { return count_; }
  void reset() {
    count_ = head_ = since_restart_ = 0;
    previous_norm_ = 0.0;
    previous_accelerated_ = false;
    acceleration_steps = history_restarts = 0;
  }
  void restart() {
    count_ = head_ = since_restart_ = 0;
    previous_accelerated_ = false;
    ++history_restarts;
  }
  std::size_t push(double norm) {
    if (previous_accelerated_ && previous_norm_ > 0.0 &&
        norm / previous_norm_ > options_.restart_factor)
      restart();
    const std::size_t slot = head_;
    head_ = (head_ + 1) % capacity();
    count_ = std::min(count_ + 1, capacity());
    ++since_restart_;
    norms_[slot] = norm;
    previous_norm_ = norm;
    return slot;
  }
  bool coefficients(std::array<double, oz_diis_capacity> &row, std::size_t slot,
                    bool distributed, OzDiisWeights &weights,
                    bool prepared = true) {
    // Carry preparation failure with the row reduction rather than adding a
    // separate synchronization for every small-vector calculation.
    std::array<double, oz_diis_capacity + 1> packet{};
    for (std::size_t j = 0; j < count_; ++j) {
      prepared = prepared && std::isfinite(row[j]);
      packet[j] = prepared ? row[j] : 0.0;
    }
    packet[count_] = prepared ? 0.0 : 1.0;
#ifdef LIBSOLVENT_HAS_MPI
    if (distributed)
      MPI_Allreduce(MPI_IN_PLACE, packet.data(), static_cast<int>(count_ + 1),
                    MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (packet[count_] != 0.0)
      throw std::runtime_error("OZ DIIS history or Gram row failed on a rank");
    for (std::size_t j = 0; j < count_; ++j) {
      if (!std::isfinite(packet[j]))
        throw std::runtime_error("OZ DIIS global Gram row overflow");
      gram_[slot * oz_diis_capacity + j] = gram_[j * oz_diis_capacity + slot] =
          packet[j];
    }
    const bool ready = count_ >= 2 && since_restart_ > options_.warmup;
    int rank = 0;
#ifdef LIBSOLVENT_HAS_MPI
    if (distributed)
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    bool accepted = false;
    if (rank == 0 && ready)
      accepted = solve(weights);
#ifdef LIBSOLVENT_HAS_MPI
    if (distributed && ready) {
      packet[0] = accepted ? 1.0 : 0.0;
      for (std::size_t j = 0; j < count_; ++j)
        packet[j + 1] = weights.value[j];
      MPI_Bcast(packet.data(), static_cast<int>(count_ + 1), MPI_DOUBLE, 0,
                MPI_COMM_WORLD);
      accepted = packet[0] != 0.0;
      for (std::size_t j = 0; j < count_; ++j)
        weights.value[j] = packet[j + 1];
    }
#else
    (void)distributed;
#endif
    previous_accelerated_ = accepted;
    if (ready && !accepted)
      restart();
    return accepted;
  }
  void candidate_rejected() { restart(); }
  void candidate_accepted() { ++acceleration_steps; }
};

class OzCpuMixing {
  OzDiisControl control_;
  std::size_t size_;
  double mixing_;
  std::vector<double> mapped_, defects_;

public:
  OzCpuMixing(const SolvationRequest &request, std::size_t size)
      : control_(request.rism_iteration), size_(size),
        mixing_(request.rism_mixing) {
    const auto capacity = control_.capacity();
    if (capacity && size > mapped_.max_size() / capacity)
      throw std::length_error("OZ DIIS history exceeds addressable storage");
    if (capacity) {
      mapped_.resize(capacity * size);
      defects_.resize(capacity * size);
    }
  }
  void reset() { control_.reset(); }
  void diagnostics(OzCorrelations &result) const {
    result.acceleration_steps = control_.acceleration_steps;
    result.history_restarts = control_.history_restarts;
  }
  void step(std::vector<double> &c, const std::vector<double> &residual,
            double norm) {
    if (!control_.enabled()) {
      for (std::size_t i = 0; i < size_; ++i) {
        c[i] += mixing_ * residual[i];
        if (!std::isfinite(c[i]))
          throw std::runtime_error("OZ linear update overflow");
      }
      return;
    }
    const auto slot = control_.push(norm);
    for (std::size_t i = 0; i < size_; ++i) {
      mapped_[slot * size_ + i] = c[i] + mixing_ * residual[i];
      defects_[slot * size_ + i] = residual[i] / norm;
      if (!std::isfinite(mapped_[slot * size_ + i]) ||
          !std::isfinite(defects_[slot * size_ + i]))
        throw std::runtime_error("OZ DIIS history has a non-finite value");
    }
    std::array<double, oz_diis_capacity> row{};
    const auto count = control_.count();
    for (std::size_t j = 0; j < count; ++j)
      for (std::size_t i = 0; i < size_; ++i)
        row[j] += defects_[slot * size_ + i] * defects_[j * size_ + i];
    OzDiisWeights weights;
    const bool accelerated = control_.coefficients(row, slot, false, weights);
    bool finite = true;
    for (std::size_t i = 0; i < size_; ++i) {
      double value = mapped_[slot * size_ + i];
      if (accelerated) {
        value = 0.0;
        for (std::size_t j = 0; j < count; ++j)
          value += weights.value[j] * mapped_[j * size_ + i];
      }
      c[i] = value;
      finite = finite && std::isfinite(value);
    }
    if (accelerated && !finite) {
      for (std::size_t i = 0; i < size_; ++i)
        c[i] = mapped_[slot * size_ + i];
      control_.candidate_rejected();
    } else if (accelerated)
      control_.candidate_accepted();
    else if (!finite)
      throw std::runtime_error("OZ DIIS linear fallback overflow");
  }
};

#ifdef LIBSOLVENT_HAS_KOKKOS
class OzDeviceMixing {
  using Exec = Kokkos::DefaultExecutionSpace;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
  using Teams = Kokkos::TeamPolicy<Exec, Kokkos::IndexType<std::size_t>>;
  using Team = typename Teams::member_type;
  using History = Kokkos::View<double **, Kokkos::LayoutRight>;
  OzDiisControl control_;
  std::size_t size_{0}, tiles_{1};
  double mixing_{0.0};
  bool distributed_{false};
  Exec execution_;
  History mapped_, defects_;
  Kokkos::View<double *> partial_, row_;
  Kokkos::View<double *>::host_mirror_type host_row_;

public:
  using Field = Kokkos::View<double *>;
  // Initialization may be enclosed by the workspace's collective setup guard.
  void initialize(const SolvationRequest &request, std::size_t size,
                  bool distributed, Exec execution = {}) {
    control_ = OzDiisControl(request.rism_iteration);
    size_ = size;
    mixing_ = request.rism_mixing;
    distributed_ = distributed;
    execution_ = execution;
    const auto capacity = control_.capacity();
    if (!capacity)
      return;
    if (size > std::vector<double>().max_size() / capacity)
      throw std::length_error(
          "OZ device DIIS history exceeds addressable storage");
    tiles_ = std::max<std::size_t>(
        1, std::min<std::size_t>(256, size / 4096 + (size % 4096 != 0)));
    mapped_ = History("oz_diis_mapped", capacity, size);
    defects_ = History("oz_diis_defects", capacity, size);
    partial_ = Field("oz_diis_dot_partial", capacity * tiles_);
    row_ = Field("oz_diis_dot_row", capacity);
    host_row_ = Kokkos::create_mirror_view(row_);
  }
  void reset() { control_.reset(); }
  void diagnostics(OzCorrelations &result) const {
    result.acceleration_steps = control_.acceleration_steps;
    result.history_restarts = control_.history_restarts;
  }
  void step(const Field &c, const Field &residual, double norm) {
    const auto execution = execution_;
    const auto size = size_;
    const double mixing = mixing_;
    if (!control_.enabled()) {
      // Keep the default iteration's single update kernel and no DIIS buffers.
      Kokkos::parallel_for(
          "oz_linear_mix", Policy(execution, 0, size),
          KOKKOS_LAMBDA(std::size_t i) { c(i) += mixing * residual(i); });
      return;
    }
    const auto slot = control_.push(norm), count = control_.count(),
               tiles = tiles_;
    const auto mapped = mapped_, defects = defects_;
    const auto partial = partial_, row_view = row_;
    const std::size_t chunk = size / tiles + (size % tiles != 0);
    bool valid = true;
    try {
      int invalid = 0;
      Kokkos::parallel_reduce(
          "oz_diis_store_history", Policy(execution, 0, size),
          KOKKOS_LAMBDA(std::size_t i, int &bad) {
            mapped(slot, i) = c(i) + mixing * residual(i);
            defects(slot, i) = residual(i) / norm;
            // Max<int> starts at the smallest int, so valid entries must
            // contribute zero as well as invalid entries contributing one.
            const int flag = !Kokkos::isfinite(mapped(slot, i)) ||
                                     !Kokkos::isfinite(defects(slot, i))
                                 ? 1
                                 : 0;
            if (flag > bad)
              bad = flag;
          },
          Kokkos::Max<int>(invalid));
      Kokkos::parallel_for(
          "oz_diis_new_gram_row", Teams(execution, count * tiles, Kokkos::AUTO),
          KOKKOS_LAMBDA(const Team &team) {
            const std::size_t block = team.league_rank(), j = block / tiles,
                              first = (block % tiles) * chunk,
                              last = first > size
                                         ? first
                                         : first +
                                               Kokkos::min(chunk, size - first);
            double sum = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, first, last),
                [&](std::size_t i, double &value) {
                  value += defects(slot, i) * defects(j, i);
                },
                sum);
            Kokkos::single(Kokkos::PerTeam(team),
                           [&] { partial(block) = sum; });
          });
      Kokkos::parallel_for(
          "oz_diis_combine_gram_row", Policy(execution, 0, count),
          KOKKOS_LAMBDA(std::size_t j) {
            double sum = 0.0;
            for (std::size_t tile = 0; tile < tiles; ++tile)
              sum += partial(j * tiles + tile);
            row_view(j) = sum;
          });
      Kokkos::deep_copy(execution, host_row_, row_view);
      execution.fence("OZ DIIS row ready for MPI");
      valid = invalid == 0;
      for (std::size_t j = 0; j < count; ++j)
        valid = valid && std::isfinite(host_row_(j));
    } catch (const std::exception &) {
      valid = false;
    }
    std::array<double, oz_diis_capacity> row{};
    if (valid)
      for (std::size_t j = 0; j < count; ++j)
        row[j] = host_row_(j);
    OzDiisWeights weights;
    const bool accelerated =
        control_.coefficients(row, slot, distributed_, weights, valid);
    int local_invalid = 0;
    valid = true;
    try {
      Kokkos::parallel_reduce(
          "oz_diis_extrapolate", Policy(execution, 0, size),
          KOKKOS_LAMBDA(std::size_t i, int &bad) {
            double value = mapped(slot, i);
            if (accelerated) {
              value = 0.0;
              for (std::size_t j = 0; j < count; ++j)
                value += weights.value[j] * mapped(j, i);
            }
            c(i) = value;
            const int flag = Kokkos::isfinite(value) ? 0 : 1;
            if (flag > bad)
              bad = flag;
          },
          Kokkos::Max<int>(local_invalid));
      execution.fence("OZ DIIS candidate ready");
    } catch (const std::exception &) {
      valid = false;
    }
    int status[2] = {valid ? 0 : 1, local_invalid};
#ifdef LIBSOLVENT_HAS_MPI
    if (distributed_)
      MPI_Allreduce(MPI_IN_PLACE, status, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (status[0])
      throw std::runtime_error("OZ DIIS candidate kernel failed on a rank");
    if (accelerated && status[1]) {
      valid = true;
      try {
        Kokkos::parallel_for(
            "oz_diis_linear_fallback", Policy(execution, 0, size),
            KOKKOS_LAMBDA(std::size_t i) { c(i) = mapped(slot, i); });
        execution.fence("OZ DIIS fallback complete");
      } catch (const std::exception &) {
        valid = false;
      }
      oz_collective_status(valid, distributed_,
                           "OZ DIIS fallback kernel failed on a rank");
      control_.candidate_rejected();
    } else if (accelerated)
      control_.candidate_accepted();
    else if (status[1])
      throw std::runtime_error("OZ DIIS linear fallback overflow");
  }
};
#endif
} // namespace libsolvent::detail
