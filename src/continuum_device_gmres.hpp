#pragma once

#include "continuum_krylov.hpp"
#include <functional>

#ifdef LIBSOLVENT_HAS_KOKKOS
#ifdef LIBSOLVENT_HAS_KOKKOS_KERNELS
#include <KokkosBlas1_dot.hpp>
#endif

namespace libsolvent::detail {

struct BoundaryDeviceKrylovResult {
  BoundaryDeviceVector solution;
  std::size_t iterations{0};
  double relative_residual{0.0};
};

template <class Distribution>
double boundary_device_vector_norm(BoundaryDeviceVector vector, std::size_t n,
                                   const Distribution& distribution) {
  return distribution.norm_local([&] {
    double scale = 0.0;
    const double invalid = std::numeric_limits<double>::infinity();
    Kokkos::parallel_reduce(
        "pcm_gmres_norm_scale", BoundaryDevicePolicy(0, n),
        KOKKOS_LAMBDA(std::size_t i, double& maximum) {
          const double value = Kokkos::isfinite(vector(i))
              ? Kokkos::fabs(vector(i))
              : invalid;
          if (value > maximum) maximum = value;
        },
        Kokkos::Max<double>(scale));
    Kokkos::fence("pcm GMRES local norm scale complete");
    scale = std::max(scale, 0.0);
    if (!std::isfinite(scale))
      throw std::runtime_error("device boundary GMRES encountered a non-finite vector");
    if (scale == 0.0) return 0.0;
    double squared = 0.0;
    Kokkos::parallel_reduce(
        "pcm_gmres_norm_sum", BoundaryDevicePolicy(0, n),
        KOKKOS_LAMBDA(std::size_t i, double& sum) {
          const double ratio = vector(i) / scale;
          sum += ratio * ratio;
        },
        squared);
    Kokkos::fence("pcm GMRES local norm sum complete");
    return scale * std::sqrt(squared);
  });
}

// Only local vector operations differ from the host policy. Allocation,
// projection staging and export are called inside the shared core's phases.
// Device launchers must have a name nvcc can emit in its host stubs.
// Only the host callbacks are type-erased; none crosses the device boundary.
class DeviceBoundaryKrylovOperations {
  using Apply = std::function<void(BoundaryDeviceVector, BoundaryDeviceVector)>;
  using Prepare = std::function<void(BoundaryDeviceVector&, BoundaryDeviceVector&)>;
  using Finish = std::function<void(BoundaryDeviceVector)>;
  Apply apply_; Prepare prepare_; Finish finish_;
  std::size_t n_{0};
  BoundaryDeviceVector rhs_, diagonal_, x_, residual_, work_, coefficients_;
  Kokkos::View<double**, Kokkos::LayoutLeft> basis_;
  decltype(Kokkos::create_mirror_view(coefficients_)) coefficient_mirror_;

public:
  template<class Distribution>
  double norm(BoundaryDeviceVector vector, const Distribution& distribution) const {
    return boundary_device_vector_norm(vector, n_, distribution);
  }
  DeviceBoundaryKrylovOperations(Apply apply, Prepare prepare, Finish finish)
      : apply_(std::move(apply)), prepare_(std::move(prepare)), finish_(std::move(finish)) {}
  void allocate(std::size_t n, std::size_t m) {
    n_ = n;
    prepare_(rhs_, diagonal_);
    if (rhs_.extent(0) != n || diagonal_.extent(0) != n)
      throw std::invalid_argument("invalid device boundary GMRES dimensions");
    x_ = BoundaryDeviceVector("pcm_gmres_solution", n);
    residual_ = BoundaryDeviceVector("pcm_gmres_residual", n);
    work_ = BoundaryDeviceVector("pcm_gmres_work", n);
    basis_ = Kokkos::View<double**, Kokkos::LayoutLeft>("pcm_gmres_basis", n, m + 1);
    coefficients_ = BoundaryDeviceVector("pcm_gmres_coefficients", m);
    coefficient_mirror_ = Kokkos::create_mirror_view(coefficients_);
    Kokkos::deep_copy(x_, 0.0);
    Kokkos::fence("pcm GMRES workspace initialization complete");
  }
  void validate_diagonal() const {
    const auto diagonal = diagonal_;
    const std::size_t n = n_;
    int invalid = 0;
    Kokkos::parallel_reduce("pcm_gmres_diagonal_status", BoundaryDevicePolicy(0, n),
        KOKKOS_LAMBDA(std::size_t i, int& bad) {
          const int flag = !Kokkos::isfinite(diagonal(i)) || diagonal(i) == 0.0 ? 1 : 0;
          if (flag > bad) bad = flag;
        }, Kokkos::Max<int>(invalid));
    Kokkos::fence("pcm GMRES diagonal validation complete");
    if (invalid > 0)
      throw std::runtime_error("matrix-free Jacobi preconditioner has an invalid diagonal");
  }
  template<class Distribution> double rhs_norm(const Distribution& d) const { return norm(rhs_, d); }
  template<class Distribution> double work_norm(const Distribution& d) const { return norm(work_, d); }
  template<class Distribution> double residual_norm(const Distribution& d) const { return norm(residual_, d); }
  void precondition_rhs() const {
    const auto rhs = rhs_, diagonal = diagonal_, work = work_;
    Kokkos::parallel_for("pcm_gmres_preconditioned_rhs", BoundaryDevicePolicy(0, n_),
        KOKKOS_LAMBDA(std::size_t i) { work(i) = rhs(i)/diagonal(i); });
    Kokkos::fence("pcm GMRES RHS preconditioning complete");
  }
  void apply_solution() { apply_(x_, work_); }
  void subtract_rhs() const {
    const auto rhs = rhs_, work = work_, residual = residual_;
    Kokkos::parallel_for("pcm_gmres_true_residual", BoundaryDevicePolicy(0, n_),
        KOKKOS_LAMBDA(std::size_t i) { residual(i) = rhs(i)-work(i); });
    Kokkos::fence("pcm GMRES true residual complete");
  }
  void precondition_residual() const {
    const auto residual = residual_, diagonal = diagonal_;
    Kokkos::parallel_for("pcm_gmres_precondition_residual", BoundaryDevicePolicy(0, n_),
        KOKKOS_LAMBDA(std::size_t i) { residual(i) /= diagonal(i); });
    Kokkos::fence("pcm GMRES residual preconditioning complete");
  }
  void first_basis(double beta) const {
    const auto residual = residual_;
    const auto basis = basis_;
    Kokkos::parallel_for("pcm_gmres_first_basis", BoundaryDevicePolicy(0, n_),
        KOKKOS_LAMBDA(std::size_t i) { basis(i, 0) = residual(i)/beta; });
    Kokkos::fence("pcm GMRES first basis complete");
  }
  void apply_basis(std::size_t j) {
    BoundaryDeviceVector current = Kokkos::subview(basis_, Kokkos::ALL(), j);
    apply_(current, work_);
  }
  void precondition_work() const {
    const auto work = work_, diagonal = diagonal_;
    Kokkos::parallel_for("pcm_gmres_precondition_work", BoundaryDevicePolicy(0, n_),
        KOKKOS_LAMBDA(std::size_t i) { work(i) /= diagonal(i); });
    Kokkos::fence("pcm GMRES Arnoldi preconditioning complete");
  }
  void project(std::size_t j, std::vector<double>& projections, bool) const {
    const auto projection_device = Kokkos::subview(
        coefficients_, std::make_pair(std::size_t{0}, j + 1));
#ifdef LIBSOLVENT_HAS_KOKKOS_KERNELS
    const auto basis_active = Kokkos::subview(
        basis_, Kokkos::ALL(), std::make_pair(std::size_t{0}, j + 1));
    KokkosBlas::dot(projection_device, basis_active, work_);
#else
    const auto basis = basis_;
    const auto work = work_, coefficients = coefficients_;
    const std::size_t n = n_;
    using Teams = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
    Kokkos::parallel_for("pcm_gmres_projections", Teams(static_cast<int>(j + 1), Kokkos::AUTO),
        KOKKOS_LAMBDA(const typename Teams::member_type& team) {
          const std::size_t k = team.league_rank();
          double projection = 0.0;
          Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, n),
              [&](std::size_t i, double& sum) { sum += basis(i, k)*work(i); }, projection);
          Kokkos::single(Kokkos::PerTeam(team), [&] { coefficients(k) = projection; });
        });
#endif
    const auto projection_host = Kokkos::subview(
        coefficient_mirror_, std::make_pair(std::size_t{0}, j + 1));
    Kokkos::deep_copy(projection_host, projection_device);
    Kokkos::fence("pcm GMRES projection host staging complete");
    for (std::size_t k = 0; k <= j; ++k) projections[k] = coefficient_mirror_(k);
  }
  void orthogonalize(std::size_t j, const std::vector<double>& projections, bool) const {
    for (std::size_t k = 0; k <= j; ++k) coefficient_mirror_(k) = projections[k];
    Kokkos::deep_copy(
        Kokkos::subview(coefficients_, std::make_pair(std::size_t{0}, j + 1)),
        Kokkos::subview(coefficient_mirror_, std::make_pair(std::size_t{0}, j + 1)));
    const auto coefficients = coefficients_, work = work_;
    const auto basis = basis_;
    Kokkos::parallel_for("pcm_gmres_orthogonalize", BoundaryDevicePolicy(0, n_),
        KOKKOS_LAMBDA(std::size_t i) {
          double correction = 0.0;
          for (std::size_t k = 0; k <= j; ++k) correction += coefficients(k)*basis(i, k);
          work(i) -= correction;
        });
    Kokkos::fence("pcm GMRES Arnoldi correction complete");
  }
  void next_basis(std::size_t j, double norm) const {
    const auto basis = basis_;
    const auto work = work_;
    Kokkos::parallel_for("pcm_gmres_next_basis", BoundaryDevicePolicy(0, n_),
        KOKKOS_LAMBDA(std::size_t i) { basis(i, j + 1) = work(i)/norm; });
    Kokkos::fence("pcm GMRES next basis complete");
  }
  void update_solution(std::size_t active, const std::vector<double>& y) const {
    for (std::size_t j = 0; j < active; ++j) coefficient_mirror_(j) = y[j];
    Kokkos::deep_copy(
        Kokkos::subview(coefficients_, std::make_pair(std::size_t{0}, active)),
        Kokkos::subview(coefficient_mirror_, std::make_pair(std::size_t{0}, active)));
    const auto x = x_, coefficients = coefficients_;
    const auto basis = basis_;
    Kokkos::parallel_for("pcm_gmres_solution_update", BoundaryDevicePolicy(0, n_),
        KOKKOS_LAMBDA(std::size_t i) {
          double update = 0.0;
          for (std::size_t j = 0; j < active; ++j) update += basis(i, j)*coefficients(j);
          x(i) += update;
        });
    Kokkos::fence("pcm GMRES solution update complete");
  }
  void finish() {
    Kokkos::fence("pcm GMRES solution complete");
    finish_(x_);
  }
  BoundaryDeviceVector solution() const { return x_; }
};

template<class Apply, class Prepare, class Finish, class Distribution>
inline BoundaryDeviceKrylovResult device_boundary_gmres_prepared(
    Apply& apply, Prepare& prepare, Finish& finish,
    const ContinuumIterationOptions& options, const Distribution& distribution) {
  DeviceBoundaryKrylovOperations operations(std::ref(apply), std::ref(prepare), std::ref(finish));
  const auto progress = boundary_gmres_core(operations, options, distribution);
  return {operations.solution(), progress.iterations, progress.relative_residual};
}

// The complete local solution remains in the execution space. No large
// solution vector crosses the host boundary at the end of this overload.
template<class Apply, class Distribution>
inline BoundaryDeviceKrylovResult device_boundary_gmres_view(
    Apply apply, BoundaryDeviceVector rhs, BoundaryDeviceVector diagonal,
    const ContinuumIterationOptions& options, const Distribution& distribution) {
  auto prepare = [&](BoundaryDeviceVector& local_rhs, BoundaryDeviceVector& local_diagonal) {
    local_rhs = rhs; local_diagonal = diagonal;
  };
  auto finish = [](BoundaryDeviceVector) {};
  return device_boundary_gmres_prepared(apply, prepare, finish, options, distribution);
}

// Host-vector compatibility adapter. Production MatrixFree clients use the
// device-view overload above. This adapter's upload/export happen
// inside the same initial/final phases as host and device-view clients.
template<class Result, class Apply, class Distribution>
inline Result device_boundary_gmres(Apply apply, const std::vector<double>& rhs_host,
    const std::vector<double>& diagonal_host, const ContinuumIterationOptions& options,
    const Distribution& distribution) {
  Result result;
  auto prepare = [&](BoundaryDeviceVector& rhs, BoundaryDeviceVector& diagonal) {
    const std::size_t n = distribution.tile().count;
    if (rhs_host.size() != n || diagonal_host.size() != n)
      throw std::invalid_argument("invalid device boundary GMRES dimensions");
    rhs = BoundaryDeviceVector("pcm_gmres_rhs", n);
    diagonal = BoundaryDeviceVector("pcm_gmres_diagonal", n);
    auto rhs_mirror = Kokkos::create_mirror_view(rhs);
    auto diagonal_mirror = Kokkos::create_mirror_view(diagonal);
    for (std::size_t i = 0; i < n; ++i) {
      rhs_mirror(i) = rhs_host[i]; diagonal_mirror(i) = diagonal_host[i];
    }
    Kokkos::deep_copy(rhs, rhs_mirror); Kokkos::deep_copy(diagonal, diagonal_mirror);
    Kokkos::fence("pcm GMRES input adapter upload complete");
  };
  auto finish = [&](BoundaryDeviceVector solution) {
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solution);
    result.solution.resize(solution.extent(0));
    for (std::size_t i = 0; i < result.solution.size(); ++i) result.solution[i] = host(i);
  };
  const auto solved = device_boundary_gmres_prepared(apply, prepare, finish, options, distribution);
  result.iterations = solved.iterations;
  result.relative_residual = solved.relative_residual;
  return result;
}
} // namespace libsolvent::detail
#endif
