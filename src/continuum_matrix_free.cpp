#include "reaction_potential.hpp"
#include "continuum_boundary.hpp"
#include "continuum_krylov.hpp"
#include "continuum_device_gmres.hpp"
#include "continuum_calibration_internal.hpp"
#include "hard_sphere_device_gradient.hpp"
#include "mpi_surface.hpp"
#include "libsolvent/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace libsolvent::detail {
namespace {
constexpr double pi = 3.1415926535897932384626433832795;
constexpr double coulomb_prefactor = 14.3996454784255;
enum class BoundaryAction { SingleLayer, DoubleLayer, Dielectric };

struct LocalVector {
  std::vector<double> host;
#ifdef LIBSOLVENT_HAS_KOKKOS
  BoundaryDeviceVector device;
#endif
};

#ifdef LIBSOLVENT_HAS_KOKKOS
struct DeviceBoundary {
  using Points = HardSphereDeviceGradientData::Points;
  using Sources = HardSphereDeviceGradientData::Sources;
  using State = HardSphereDeviceGradientData::Coefficients;
  Points points;
  Sources sources;
  State state;
  BoundaryDeviceVector global_input;
  decltype(Kokkos::create_mirror_view(global_input)) host_global, host_local;
  std::unique_ptr<HardSphereDeviceGradientData> gradient;

  DeviceBoundary(std::size_t n, RangeTile tile, std::size_t source_count)
      : points("pcm_matrix_free_points", n), sources("pcm_matrix_free_sources", source_count),
        global_input("pcm_matrix_free_global_input", n),
        host_global(Kokkos::create_mirror_view(global_input)),
        host_local("pcm_matrix_free_host_local", tile.count) {}

  void apply(BoundaryDeviceVector x, BoundaryDeviceVector y,
             BoundaryAction action, bool transpose, double f, std::size_t begin) const {
    const auto p = points;
    const std::size_t n = x.extent(0), count = y.extent(0);
    const int which = static_cast<int>(action);
    Kokkos::parallel_for("libsolvent::pcm_matrix_free_apply", BoundaryDevicePolicy(0, count),
      KOKKOS_LAMBDA(std::size_t local) {
        const std::size_t i = begin+local;
        const bool single = which == static_cast<int>(BoundaryAction::SingleLayer);
        double value = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
          double kernel;
          if (i == j) {
            const double self = 2.0*Kokkos::sqrt(pi/p(i, 6));
            kernel = single ? self : -0.5*self*p(i, 6)/p(i, 7);
          } else {
            const double dx = p(i, 0)-p(j, 0), dy = p(i, 1)-p(j, 1), dz = p(i, 2)-p(j, 2);
            const double r = Kokkos::fmax(Kokkos::sqrt(dx*dx+dy*dy+dz*dz), 1.0e-8);
            if (single) kernel = 1.0/r;
            else if (transpose)
              kernel = -(dx*p(i, 3)+dy*p(i, 4)+dz*p(i, 5))*p(i, 6)/(r*r*r);
            else kernel = (dx*p(j, 3)+dy*p(j, 4)+dz*p(j, 5))*p(j, 6)/(r*r*r);
          }
          value += kernel*x(j);
        }
        y(local) = which == static_cast<int>(BoundaryAction::Dielectric)
            ? x(i)-f*value/(2.0*pi) : value;
      });
  }
};

void prepare_pcm_device_diagonals(
    const DeviceBoundary& device, Kokkos::View<double*> potential,
    Kokkos::View<double*> single_diagonal,
    Kokkos::View<double*> dielectric_diagonal, std::size_t begin,
    std::size_t count, double f) {
  const auto p = device.points;
  const auto src = device.sources;
  const double pi_value = 3.1415926535897932384626433832795;
  Kokkos::parallel_for("pcm_potential_diagonals", BoundaryDevicePolicy(0, count),
      KOKKOS_LAMBDA(std::size_t local) {
        const std::size_t i = begin + local;
        const double self = 2.0 * Kokkos::sqrt(pi_value / p(i, 6));
        single_diagonal(local) = self;
        dielectric_diagonal(local) =
            1.0 + f * self * p(i, 6) / (4.0 * pi_value * p(i, 7));
        double value = 0.0;
        for (std::size_t a = 0; a < src.extent(0); ++a) {
          const double dx = p(i, 0) - src(a, 0);
          const double dy = p(i, 1) - src(a, 1);
          const double dz = p(i, 2) - src(a, 2);
          const double r = Kokkos::fmax(
              Kokkos::sqrt(dx * dx + dy * dy + dz * dz), 1.0e-8);
          value += src(a, 3) / r;
        }
        potential(local) = value;
      });
}
#endif

class BoundaryOperator {
public:
  BoundaryOperator(const SolvationRequest& request, std::vector<SurfacePoint> surface,
                   const BoundaryDistribution& distribution, bool with_gradient, double f)
      : surface_(std::move(surface)), distribution_(distribution),
        device_enabled_(use_kokkos(request.parallel)) {
    const std::size_t n = surface_.size();
    const auto tile = distribution_.tile();
    potential_ = allocate("pcm_potential");
    single_diagonal_ = allocate("pcm_single_diagonal");
    dielectric_diagonal_ = allocate("pcm_dielectric_diagonal");
    sources_.reserve(electrostatic_source_count(request));
    for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
      sources_.push_back({position, charge});
    });
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (device_enabled_) {
      const auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
      if (n > limit/(8*sizeof(double)) || sources_.size() > limit/(4*sizeof(double)))
        throw std::length_error("matrix-free device geometry exceeds the addressable range");
      direct_ = use_device_direct_mpi(request.parallel);
      device_ = std::make_unique<DeviceBoundary>(n, tile, sources_.size());
      if (with_gradient) {
        device_->state = DeviceBoundary::State("pcm_gradient_global_state", n);
        device_->gradient = std::make_unique<HardSphereDeviceGradientData>(
            surface_, request.molecule.atoms.size(), tile);
      }
    }
    auto hp = device_ ? Kokkos::create_mirror_view(device_->points)
                      : decltype(Kokkos::create_mirror_view(device_->points)){};
#else
    (void)with_gradient;
#endif
    if (!device_enabled_) {
      radii_host_.resize(n);
    }
    for (std::size_t i = 0; i < n; ++i) {
      const auto& point = surface_[i];
      if (point.atom_index >= request.molecule.atoms.size() ||
          !std::isfinite(point.area) || point.area <= 0.0)
        throw std::invalid_argument("matrix-free boundary requires positive tessera areas and valid owners");
      const double radius = norm(point.position-request.molecule.atoms[point.atom_index].position);
      if (!std::isfinite(radius) || radius <= 0.0)
        throw std::invalid_argument("matrix-free boundary requires positive cavity radii");
#ifdef LIBSOLVENT_HAS_KOKKOS
      if (device_) {
        hp(i, 0) = point.position.x; hp(i, 1) = point.position.y; hp(i, 2) = point.position.z;
        hp(i, 3) = point.normal.x; hp(i, 4) = point.normal.y; hp(i, 5) = point.normal.z;
        hp(i, 6) = point.area; hp(i, 7) = radius;
        continue;
      }
#endif
      radii_host_[i] = radius;
      if (i >= tile.begin && i-tile.begin < tile.count) {
        const std::size_t local = i-tile.begin;
        const double self = 2.0*std::sqrt(pi/point.area);
        single_diagonal_.host[local] = self;
        const double double_diagonal = -0.5*self*point.area/radius;
        dielectric_diagonal_.host[local] = 1.0-f*double_diagonal/(2.0*pi);
        for (const auto& source : sources_)
          potential_.host[local] += source.charge/std::max(norm(point.position-source.position), 1.0e-8);
      }
    }
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (device_) {
      auto hs = Kokkos::create_mirror_view(device_->sources);
      for (std::size_t a = 0; a < sources_.size(); ++a) {
        hs(a, 0) = sources_[a].position.x; hs(a, 1) = sources_[a].position.y;
        hs(a, 2) = sources_[a].position.z; hs(a, 3) = sources_[a].charge;
      }
      Kokkos::deep_copy(device_->points, hp); Kokkos::deep_copy(device_->sources, hs);
      const std::size_t begin = tile.begin;
      prepare_pcm_device_diagonals(*device_, potential_.device,
                                   single_diagonal_.device,
                                   dielectric_diagonal_.device, begin,
                                   tile.count, f);
      Kokkos::fence("pcm potential and diagonals complete");
    }
#endif
  }

  LocalVector allocate(const char* label) const {
    LocalVector vector;
    (void)label;
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (device_enabled_) vector.device = BoundaryDeviceVector(label, distribution_.tile().count);
    else
#endif
      vector.host.resize(distribution_.tile().count);
    return vector;
  }
  const std::vector<SurfacePoint>& surface() const { return surface_; }
  const LocalVector& potential() const { return potential_; }
  const LocalVector& diagonal(BoundaryAction action) const {
    return action == BoundaryAction::SingleLayer ? single_diagonal_ : dielectric_diagonal_;
  }
  bool device_enabled() const { return device_enabled_; }
#ifdef LIBSOLVENT_HAS_KOKKOS
  const DeviceBoundary& device() const { return *device_; }
  bool direct() const { return direct_; }
  void apply_device(BoundaryDeviceVector local, BoundaryDeviceVector output,
                    BoundaryAction action, bool transpose, double f) const {
    const auto full = distribution_.gather_device(local, device_->global_input,
        device_->host_local, device_->host_global, direct_);
    distribution_.phase("matrix-free boundary application failed on a rank", [&] {
      distribution_.measure_operator([&] {
        device_->apply(full, output, action, transpose, f, distribution_.tile().begin);
        Kokkos::fence("pcm matrix-free boundary application complete");
      });
    });
  }
#endif
  std::vector<double> apply_host(const std::vector<double>& local, BoundaryAction action,
                                 bool transpose, double f) const {
    const auto& full = distribution_.gather(local);
    std::vector<double> output;
    distribution_.phase("matrix-free boundary application failed on a rank", [&] {
      const auto tile = distribution_.tile();
      output.resize(tile.count);
      distribution_.measure_operator([&] { apply_host_rows(full, output, tile, action, transpose, f); });
    });
    return output;
  }
  // Arbitrary contiguous rows use the same body as production. Probe rows
  // need not belong to this rank, so self terms are indexed by global geometry.
  LIBSOLVENT_BOUNDARY_NOINLINE void apply_host_rows(const std::vector<double>& full,
      std::vector<double>& output, RangeTile rows, BoundaryAction action, bool transpose, double f) const {
    const bool single = action == BoundaryAction::SingleLayer;
    for (std::size_t l = 0; l < rows.count; ++l) {
      const std::size_t i = rows.begin+l;
      const auto& point = surface_[i];
      const double self = 2.0*std::sqrt(pi/point.area);
      double value = (single ? self : -0.5*self*point.area/radii_host_[i])*full[i];
      for (std::size_t j = 0; j < surface_.size(); ++j) {
        if (i == j) continue;
        const Vec3 displacement = point.position-surface_[j].position;
        const double r = std::max(norm(displacement), 1.0e-8);
        const double kernel = single ? 1.0/r : transpose
            ? -dot(displacement, point.normal)*point.area/(r*r*r)
            : dot(displacement, surface_[j].normal)*surface_[j].area/(r*r*r);
        value += kernel*full[j];
      }
      output[l] = action == BoundaryAction::Dielectric ? full[i]-f*value/(2.0*pi) : value;
    }
  }
  LocalVector apply(const LocalVector& local, BoundaryAction action, bool transpose, double f) const {
    LocalVector output;
    distribution_.phase("matrix-free action output allocation failed on a rank", [&] {
      output = allocate("pcm_action_output");
    });
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (device_enabled_) apply_device(local.device, output.device, action, transpose, f);
    else
#endif
      output.host = apply_host(local.host, action, transpose, f);
    return output;
  }
private:
  std::vector<SurfacePoint> surface_;
  const BoundaryDistribution& distribution_;
  std::vector<ChargeSource> sources_;
  std::vector<double> radii_host_;
  LocalVector potential_, single_diagonal_, dielectric_diagonal_;
  bool device_enabled_;
#ifdef LIBSOLVENT_HAS_KOKKOS
  std::unique_ptr<DeviceBoundary> device_;
  bool direct_{false};
#endif
};
} // namespace

ContinuumCapacityCalibration calibrate_hard_sphere_boundary_capacity(
    const SolvationRequest& request, const ContinuumCalibrationOptions& options) {
  const bool distributed = boundary_distributed_request(request);
  auto surface = build_shared_surface(distributed, [&] { return density_cavity_surface(request); },
      distributed ? static_cast<std::size_t>(std::numeric_limits<int>::max())
                  : std::vector<SurfacePoint>().max_size());
  BoundaryDistribution d(request, surface.size());
  const std::size_t rows = std::min(options.sample_rows, surface.size());
  const RangeTile probe{(surface.size()-rows)/2, rows};
  const bool conductor = request.model == ModelKind::COSMO;
  const double eps = std::max(request.solvent.dielectric, 1.0);
  const double f = (1.0-1.0/eps)/(1.0+1.0/eps);
  std::unique_ptr<BoundaryOperator> storage;
  std::vector<double> input, output;
#ifdef LIBSOLVENT_HAS_KOKKOS
  BoundaryDeviceVector device_output;
#endif
  d.phase("HardSphere capacity probe preparation failed on a rank", [&] {
    storage = std::make_unique<BoundaryOperator>(request, std::move(surface), d, false, f);
    if (!storage->device_enabled()) {
      input.resize(d.global_size()); output.resize(rows);
      for (std::size_t j = 0; j < input.size(); ++j)
        input[j] = 1.0+static_cast<double>(static_cast<int>(j%17)-8)/32.0;
    }
#ifdef LIBSOLVENT_HAS_KOKKOS
    else {
      device_output = BoundaryDeviceVector("pcm_capacity_probe_output", rows);
      auto h = Kokkos::create_mirror_view(storage->device().global_input);
      for (std::size_t j = 0; j < d.global_size(); ++j)
        h(j) = 1.0+static_cast<double>(static_cast<int>(j%17)-8)/32.0;
      Kokkos::deep_copy(storage->device().global_input, h);
      Kokkos::fence("pcm capacity probe ready");
    }
#endif
  });
  const auto& b = *storage;
  const std::array<BoundaryAction, 3> actions{BoundaryAction::SingleLayer,
      BoundaryAction::Dielectric, BoundaryAction::Dielectric};
  const auto apply = [&](std::size_t which) {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      b.device().apply(b.device().global_input, device_output, actions[which], which==2, f, probe.begin);
      Kokkos::fence("pcm capacity probe kernel complete");
      return;
    }
#endif
    b.apply_host_rows(input, output, probe, actions[which], which==2, f);
    std::atomic_signal_fence(std::memory_order_seq_cst);
  };
  const std::size_t count = conductor ? 1 : 3;
  d.phase("HardSphere capacity probe output is invalid on a rank", [&] {
    for (std::size_t which = 0; which < count; ++which) {
      apply(which);
#ifdef LIBSOLVENT_HAS_KOKKOS
      if (b.device_enabled()) {
        auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, device_output);
        for (std::size_t l = 0; l < rows; ++l)
          if (!std::isfinite(h(l))) throw std::overflow_error("capacity probe operator overflow");
      } else
#endif
      for (double value : output)
        if (!std::isfinite(value)) throw std::overflow_error("capacity probe operator overflow");
    }
  });
  return measure_boundary_capacity(d, options, probe, count, conductor ? "S" : "S+M+MT", [&] {
    for (std::size_t which = 0; which < count; ++which) apply(which);
  });
}

SolvationResult solve_matrix_free_continuum_electrostatics(
    const SolvationRequest& request, bool with_gradient) {
  if (request.model == ModelKind::RISM3D)
    throw std::invalid_argument("RISM3D does not use the matrix-free continuum operator");
  if (with_gradient && !request.electron_density.empty() &&
      (request.use_density_cavity || request.use_density_isosurface))
    throw std::invalid_argument("matrix-free density-driven cavities require the numerical gradient adapter");
  SolvationResult result;
  result.distributed = boundary_distributed_request(request);
  if (result.distributed && !mpi_runtime_initialized())
    throw std::runtime_error("matrix-free MPI solve requires active MPI_Init");
  auto surface = build_shared_surface(result.distributed, [&] { return density_cavity_surface(request); },
      result.distributed ? static_cast<std::size_t>(std::numeric_limits<int>::max())
                         : std::vector<SurfacePoint>().max_size());
  BoundaryDistribution d(request, surface.size());
  d.phase("matrix-free result allocation failed on a rank", [&] {
    if (with_gradient) result.gradient.resize(request.molecule.atoms.size());
  });
  const double eps = std::max(request.solvent.dielectric, 1.0);
  if (eps == 1.0 || surface.empty()) {
    result.reaction_potential = sample_continuum_reaction_potential(
        request, surface, {}, 0, 0.0, result.distributed);
    { result.continuum_timings = d.timings(); return result; }
  }
  const bool conductor = request.model == ModelKind::COSMO;
  const double f = (1.0-1.0/eps)/(1.0+1.0/eps);
  const double scale = conductor
      ? (1.0-1.0/eps)/(1.0+request.solvent.cosmo_dielectric_offset/eps): 1.0;
  std::unique_ptr<BoundaryOperator> storage;
  d.phase("matrix-free boundary/device workspace construction failed on a rank", [&] {
    storage = std::make_unique<BoundaryOperator>(request, std::move(surface), d, with_gradient, f);
  });
  const auto& b = *storage;
  const auto tile = d.tile();
  const auto& potential = b.potential();
  auto run = [&](const LocalVector& rhs, BoundaryAction action, bool transpose = false) {
    LocalVector output;
    std::size_t iterations = 0; double residual = 0.0;
    const auto& diagonal = b.diagonal(action);
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      auto solved = device_boundary_gmres_view(
          [&](BoundaryDeviceVector input, BoundaryDeviceVector result) {
            b.apply_device(input, result, action, transpose, f);
          }, rhs.device, diagonal.device, request.continuum_iteration, d);
      output.device = solved.solution; iterations = solved.iterations; residual = solved.relative_residual;
    } else
#endif
    {
      auto solved = matrix_free_gmres(
          [&](const std::vector<double>& input) { return b.apply_host(input, action, transpose, f); },
          rhs.host, diagonal.host, request.continuum_iteration, d);
      output.host = std::move(solved.solution); iterations = solved.iterations; residual = solved.relative_residual;
    }
    d.phase("matrix-free iteration diagnostics overflow", [&] {
      if (iterations > std::numeric_limits<std::size_t>::max()-result.iterations)
        throw std::length_error("continuum iteration count exceeds the addressable range");
      result.iterations += iterations; result.residual = std::max(result.residual, residual);
    });
    return output;
  };
  LocalVector rhs, bv;
  if (!conductor) bv = b.apply(potential, BoundaryAction::DoubleLayer, false, f);
  d.phase("matrix-free right hand side preparation failed on a rank", [&] {
    rhs = b.allocate("pcm_rhs");
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      const auto v = potential.device, r = rhs.device, db = bv.device;
      Kokkos::parallel_for("pcm_rhs", BoundaryDevicePolicy(0, tile.count),
        KOKKOS_LAMBDA(std::size_t l) { r(l) = conductor ? -v(l) : -f*(v(l)-db(l)/(2.0*pi)); });
      Kokkos::fence("pcm rhs complete");
    } else
#endif
      for (std::size_t l = 0; l < tile.count; ++l)
        rhs.host[l] = conductor ? -potential.host[l] : -f*(potential.host[l]-bv.host[l]/(2.0*pi));
  });
  auto y = conductor ? std::move(rhs) : run(rhs, BoundaryAction::Dielectric);
  const auto q = run(y, BoundaryAction::SingleLayer);
  double local_energy = 0.0;
  d.phase("matrix-free local energy contraction failed on a rank", [&] {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      const auto v = potential.device, charges = q.device;
      Kokkos::parallel_reduce("pcm_energy", BoundaryDevicePolicy(0, tile.count),
        KOKKOS_LAMBDA(std::size_t l, double& sum) { sum += v(l)*charges(l); }, local_energy);
      Kokkos::fence("pcm local energy complete");
    } else
#endif
    {
      long double energy = 0.0L;
      for (std::size_t l = 0; l < tile.count; ++l)
        energy += static_cast<long double>(potential.host[l])*q.host[l];
      local_energy = static_cast<double>(energy);
    }
    if (!std::isfinite(local_energy)) throw std::overflow_error("matrix-free local energy overflow");
  });
  result.energy = 0.5*coulomb_prefactor*scale*d.sum(local_energy);
  d.phase("matrix-free global energy overflow", [&] {
    if (!std::isfinite(result.energy)) throw std::overflow_error("matrix-free global energy overflow");
  });
  if (!with_gradient && request.reaction_potential_points.empty()) { result.continuum_timings = d.timings(); return result; }
  LocalVector z, lambda, response;
  if (!conductor) {
    z = run(potential, BoundaryAction::SingleLayer);
    lambda = run(z, BoundaryAction::Dielectric, true);
  }
  d.phase("matrix-free variational response preparation failed on a rank", [&] {
    response = b.allocate("pcm_potential_response");
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      const auto a = response.device, charge = q.device, left = z.device, ll = lambda.device;
      Kokkos::parallel_for("pcm_variational_response", BoundaryDevicePolicy(0, tile.count),
        KOKKOS_LAMBDA(std::size_t l) { a(l) = conductor ? 2.0*charge(l) : charge(l)+(1.0-f)*ll(l)-left(l); });
      Kokkos::fence("pcm variational response complete");
    } else
#endif
      for (std::size_t l = 0; l < tile.count; ++l)
        response.host[l] = conductor ? 2.0*q.host[l] : q.host[l]+(1.0-f)*lambda.host[l]-z.host[l];
  });
  if (!request.reaction_potential_points.empty()) {
    // Reuse device geometry and its local response. Only queries and their
    // requested result cross the device boundary for this sampling step.
    const double response_scale = 0.5*scale;
    d.phase("invalid local matrix-free reaction coefficients", [&] {
      if (!std::isfinite(response_scale)) throw std::overflow_error("reaction coefficient scale overflow");
#ifdef LIBSOLVENT_HAS_KOKKOS
      if (b.device_enabled()) {
        const auto a = response.device; int invalid = 0;
        Kokkos::parallel_reduce("pcm_reaction_coefficient_status", BoundaryDevicePolicy(0, tile.count),
          KOKKOS_LAMBDA(std::size_t l, int& bad) { if (!Kokkos::isfinite(a(l)*response_scale)) ++bad; }, invalid);
        Kokkos::fence("pcm reaction coefficient validation complete");
        if (invalid) throw std::overflow_error("reaction coefficient overflow");
      } else
#endif
        for (double value : response.host)
          if (!std::isfinite(value*response_scale)) throw std::overflow_error("reaction coefficient overflow");
    });
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      const auto p = b.device().points; const auto a = response.device; const auto begin = tile.begin;
      result.reaction_potential = sample_device_reaction_potential(
          request.reaction_potential_points, tile.count,
          KOKKOS_LAMBDA(std::size_t l) {
            const std::size_t i = begin+l;
            return ReactionCharge{p(i, 0), p(i, 1), p(i, 2), response_scale*a(l)};
          }, 1e-8, result.distributed);
    } else
#endif
      result.reaction_potential = sample_cpu_reaction_potential(
          request.reaction_potential_points, tile.count,
          [&](std::size_t l) {
            const auto& p = b.surface()[tile.begin+l].position;
            return ReactionCharge{p.x, p.y, p.z, response_scale*response.host[l]};
          }, 1e-8, result.distributed);
  }
  if (!with_gradient) { result.continuum_timings = d.timings(); return result; }
  LocalVector left_b, right_b;
  if (!conductor) d.phase("matrix-free double-layer weights preparation failed on a rank", [&] {
    left_b = b.allocate("pcm_double_layer_left"); right_b = b.allocate("pcm_double_layer_right");
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      const auto ll = lambda.device, v = potential.device, yy = y.device;
      const auto left = left_b.device, right = right_b.device;
      Kokkos::parallel_for("pcm_double_layer_weights", BoundaryDevicePolicy(0, tile.count),
        KOKKOS_LAMBDA(std::size_t l) { left(l) = f*ll(l)/(2.0*pi); right(l) = v(l)+yy(l); });
      Kokkos::fence("pcm double-layer weights complete");
    } else
#endif
      for (std::size_t l = 0; l < tile.count; ++l) {
        left_b.host[l] = f*lambda.host[l]/(2.0*pi); right_b.host[l] = potential.host[l]+y.host[l];
      }
  });
  ContinuumBoundaryGradientWeights weights;
  d.phase("matrix-free final gradient state preparation failed on a rank", [&] {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      const auto s = b.device().state; const auto a = response.device; const auto begin = tile.begin;
      Kokkos::parallel_for("pcm_owned_potential_response", BoundaryDevicePolicy(0, tile.count),
        KOKKOS_LAMBDA(std::size_t l) { s(begin+l, 0) = a(l); });
      Kokkos::fence("pcm owned response complete");
    } else
#endif
    {
      weights.potential_response.resize(d.global_size());
      for (std::size_t l = 0; l < tile.count; ++l)
        weights.potential_response[tile.begin+l] = response.host[l];
    }
  });
  // COSMO needs only global q; derive -q after gathering. IEFPCM/SMD need
  // q, leftS, leftB and rightB. The source-response coefficient is owned-only.
  const std::array<const LocalVector*, 4> fields{&q, &z, &left_b, &right_b};
#ifdef LIBSOLVENT_HAS_KOKKOS
  const std::array<std::size_t, 4> columns{2, 1, 3, 4};
#endif
  const std::array<std::vector<double>*, 4> host_columns{
      &weights.charges, &weights.single_layer_left, &weights.double_layer_left, &weights.double_layer_right};
  for (std::size_t field = 0; field < (conductor ? 1u : 4u); ++field) {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      const std::size_t column = columns[field];
      BoundaryDeviceVector destination = Kokkos::subview(b.device().state, Kokkos::ALL(), column);
      const auto full = d.gather_device(fields[field]->device, destination,
          b.device().host_local, b.device().host_global, b.direct());
      d.phase("matrix-free final gradient state storage failed on a rank", [&] {
        // A serial/one-rank gather returns its input view. Multi-rank gathers
        // already write directly into this contiguous state column.
        if (destination.data() != full.data()) Kokkos::deep_copy(destination, full);
        Kokkos::fence("pcm final gradient state column complete");
      });
    } else
#endif
    {
      const auto& full = d.gather(fields[field]->host);
      d.phase("matrix-free final gradient state storage failed on a rank", [&] { *host_columns[field] = full; });
    }
  }
  if (conductor) d.phase("matrix-free COSMO gradient state derivation failed on a rank", [&] {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      const auto s = b.device().state; const auto n = d.global_size();
      Kokkos::parallel_for("pcm_cosmo_single_layer_left", BoundaryDevicePolicy(0, n),
        KOKKOS_LAMBDA(std::size_t i) { s(i, 1) = -s(i, 2); });
      Kokkos::fence("pcm COSMO gradient state complete");
    } else
#endif
    {
      weights.single_layer_left.resize(d.global_size());
      for (std::size_t i = 0; i < d.global_size(); ++i) weights.single_layer_left[i] = -weights.charges[i];
    }
  });
  std::vector<Vec3> gradient;
  std::vector<double> flat;
  d.phase("matrix-free continuum gradient contraction failed on a rank", [&] {
#ifdef LIBSOLVENT_HAS_KOKKOS
    if (b.device_enabled()) {
      const std::size_t moving = request.electrostatic_sources.empty() ? request.molecule.atoms.size() : 0;
      gradient = b.device().gradient->contract(b.device().points, b.device().sources,
          b.device().state, tile.begin, moving, !conductor);
    } else
#endif
      gradient = contract_continuum_boundary_gradient(request, b.surface(), weights, tile.begin, tile.begin+tile.count);
    if (gradient.size() > flat.max_size()/3) throw std::length_error("matrix-free gradient size overflows");
    flat.resize(3*gradient.size());
    for (std::size_t atom = 0; atom < gradient.size(); ++atom) {
      flat[3*atom] = gradient[atom].x; flat[3*atom+1] = gradient[atom].y; flat[3*atom+2] = gradient[atom].z;
    }
    for (double value : flat)
      if (!std::isfinite(value)) throw std::overflow_error("matrix-free local gradient overflow");
  });
  d.sum(flat);
  d.phase("matrix-free gradient result export failed on a rank", [&] {
    const double energy_scale = 0.5*coulomb_prefactor*scale;
    for (std::size_t atom = 0; atom < result.gradient.size(); ++atom) {
      result.gradient[atom] = {flat[3*atom]*energy_scale, flat[3*atom+1]*energy_scale, flat[3*atom+2]*energy_scale};
      const auto& g = result.gradient[atom];
      if (!std::isfinite(g.x) || !std::isfinite(g.y) || !std::isfinite(g.z))
        throw std::overflow_error("matrix-free global gradient overflow");
    }
  });
  { result.continuum_timings = d.timings(); return result; }
}
} // namespace libsolvent::detail
