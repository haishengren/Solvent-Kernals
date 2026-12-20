#include "libsolvent/rism.hpp"
#include "libsolvent/validation.hpp"
#include "reaction_potential.hpp"
#include "rism_long_range.hpp"
#include "rism_oz_device_physics.hpp"
#include "rism_oz_energy.hpp"
#include "rism_oz_internal.hpp"
#include "solvation_operation.hpp"
#include <array>
#include <atomic>
#include "rism_oz_mixing.hpp"
#include "rism_oz_stencil_projection.hpp"
#include "rism_oz_spectrum.hpp"
#include "rism_radial_response.hpp"
#include "hessian.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
#include <KokkosFFT.hpp>
#include "rism_oz_two_grid.hpp"
#include "rism_oz_periodic.hpp"
#include "rism_oz_response.hpp"
#include <SolventKernals/OzField.hpp>
#include <SolventKernals/OzPair.hpp>
#include <SolventKernals/OzPressure.hpp>
#endif

namespace libsolvent {
namespace {
constexpr double boltzmann_ev = 8.617333262145e-5;
constexpr double coulomb_ev_angstrom = 14.3996454784255;

Vec3 grid_position(const SolvationRequest &request, std::size_t k) {
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const double center = 0.5 * static_cast<double>(n - 1) * request.grid_spacing;
  return {static_cast<double>(k % n) * request.grid_spacing - center +
              request.rism_grid_center.x,
          static_cast<double>((k / n) % n) * request.grid_spacing - center +
              request.rism_grid_center.y,
          static_cast<double>(k / (n * n)) * request.grid_spacing - center +
              request.rism_grid_center.z};
}

double lj_energy(double radius, const Atom &atom, const RismSite &site) {
  if (atom.rism_lj_epsilon == 0.0 || site.lj_epsilon == 0.0)
    return 0.0;
  const double epsilon =
      std::sqrt(atom.rism_lj_epsilon) * std::sqrt(site.lj_epsilon);
  const double ratio =
      (0.5 * atom.rism_lj_sigma + 0.5 * site.lj_sigma) / radius;
  const double square = ratio * ratio, sixth = square * square * square;
  return 4.0 * epsilon * sixth * (sixth - 1.0);
}

std::vector<double> interaction_potential(const SolvationRequest &request,
                                          std::size_t begin_cell,
                                          std::size_t local_cells) {
  const std::size_t sites = request.solvent.rism_sites.size();
  std::vector<double> potential(sites * local_cells);
  for (std::size_t k = 0; k < local_cells; ++k) {
    const Vec3 point = grid_position(request, begin_cell + k);
    double electrostatic = 0.0;
    for_each_electrostatic_source(request, [&](const Vec3 &position,
                                               double charge) {
      const Vec3 d = point - position;
      const double radius =
          std::max(std::hypot(d.x, d.y, d.z), request.rism_minimum_distance);
      electrostatic += coulomb_ev_angstrom * charge / radius;
    });
    for (std::size_t site = 0; site < sites; ++site) {
      double value = request.solvent.rism_sites[site].charge * electrostatic;
      for (const auto &atom : request.molecule.atoms) {
        const Vec3 d = point - atom.position;
        const double radius =
            std::max(std::hypot(d.x, d.y, d.z), request.rism_minimum_distance);
        value += lj_energy(radius, atom, request.solvent.rism_sites[site]);
      }
      if (!std::isfinite(value))
        throw std::runtime_error("OZ interaction potential overflow");
      potential[site * local_cells + k] = value;
    }
  }
  return potential;
}

double closure_excess(double argument, bool hnc) {
  // expm1 retains accuracy near bulk. Negative infinity from a very large
  // repulsive beta*u naturally gives -1; positive overflow is an error.
  const double excess = hnc || argument < 0.0 ? std::expm1(argument) : argument;
  if (!std::isfinite(excess))
    throw std::runtime_error(
        "OZ closure diverged; reduce mixing or inspect potential/response");
  return excess;
}

using Correlations = detail::OzCorrelations;
using Point = detail::OzStencilPoint;

bool needs_stencil_fields(const SolvationRequest &request) {
  return request.derivatives == DerivativeLevel::Hessian &&
         request.rism_iteration.hessian_seed != RismHessianSeed::Independent;
}

#ifdef LIBSOLVENT_HAS_KOKKOS
KOKKOS_INLINE_FUNCTION
#else
inline
#endif
double stencil_direct(RismHessianSeed mode, bool mirror, double base, double plus,
                      double minus_beta_u, bool hnc) {
  const double estimate = mirror ? base + (base - plus) : base;
  if (mode != RismHessianSeed::ClosureTransport && mode != RismHessianSeed::ProjectedClosure)
    return estimate;
  const double argument = minus_beta_u + estimate;
  // On KH's enhanced branch c = -beta*u exactly; avoid gamma subtraction.
  if (!hnc && argument >= 0.0) return minus_beta_u;
#ifdef LIBSOLVENT_HAS_KOKKOS
  return Kokkos::expm1(argument) - estimate;
#else
  return std::expm1(argument) - estimate;
#endif
}

class SerialOzWorkspace final : public detail::OzCorrelationWorkspace {
  struct Term {
    std::size_t x, y, z;
    double weight;
  };
  std::size_t n, cells, sites, size;
  std::vector<std::vector<Term>> terms;
  std::unique_ptr<detail::RadialReferenceConvolution> radial;
  std::vector<double> update, potential_, response_c_, xvv_k0_;
  detail::OzLongRangeFields long_range_;
  bool has_long_range_{false}, total_direct_restored_{false};
  std::vector<double> center_seed_, positive_seed_, center_direct_, positive_direct_;
  detail::OzCpuMixing mixer;

public:
  explicit SerialOzWorkspace(const SolvationRequest &request)
      : n(std::max<std::size_t>(request.grid_points, 4)), cells(n * n * n),
        sites(request.solvent.rism_sites.size()), size(sites * cells),
        terms(sites * sites), update(size), mixer(request, size) {
    if (needs_stencil_fields(request)) {
      if (request.rism_iteration.hessian_seed == RismHessianSeed::ProjectedClosure) {
        center_direct_.resize(size); positive_direct_.resize(size);
      }
      center_seed_.resize(size);
      if (request.rism_iteration.hessian_seed != RismHessianSeed::CopyDirect)
        positive_seed_.resize(size);
    }
    if (detail::has_radial_response(request.solvent))
      radial = std::make_unique<detail::RadialReferenceConvolution>(request);
    else
      for (std::size_t pair = 0; pair < sites * sites; ++pair)
        for (std::size_t k = 0; k < cells; ++k) {
          const double weight =
              request.solvent.rism_bulk_susceptibility[pair * cells + k];
          if (weight != 0.0)
            terms[pair].push_back({k % n, (k / n) % n, k / (n * n), weight});
        }
  }
  RismOzResponsePath response_path() const override {
    return radial ? RismOzResponsePath::RadialReferenceDFT
                  : RismOzResponsePath::RealSpaceConvolution;
  }
  const std::vector<double> *prepared_host_potential() const override {
    return &potential_;
  }
  void prepare(const SolvationRequest &request) override {
    mixer.reset();
    potential_ = interaction_potential(request, 0, cells);
    long_range_ = detail::make_oz_long_range_fields(request, 0, cells, false);
    xvv_k0_ = detail::make_oz_xvv_k0_correction(request, n);
    has_long_range_ = detail::oz_long_range_enabled(request);
    total_direct_restored_ = false;
    const bool hnc = request.rism_closure == RismClosure::HNC;
    const double thermal = boltzmann_ev * request.solvent.temperature;
    result_ = {};
    result_.z_extent = n;
    result_.response_spectrum_bytes = radial ? radial->spectrum_bytes() : 0;
    result_.long_range_path = has_long_range_
                                 ? RismLongRangePath::RealSpaceAsymptotic
                                 : RismLongRangePath::Disabled;
    result_.c.resize(size);
    result_.h.resize(size);
    if (has_long_range_)
      response_c_.resize(size);
    const auto mode = request.rism_iteration.hessian_seed;
    const bool seeded = !center_seed_.empty() && stencil_point != Point::Center;
    const bool mirror = stencil_point == Point::Minus && !positive_seed_.empty();
    projection_used = false;
    if (seeded && mode == RismHessianSeed::ProjectedClosure) {
      detail::OzStencilBasis basis{center_direct_.data(), center_seed_.data(),
          positive_direct_.data(), positive_seed_.data(), n, stencil_stride,
          inverse_displacement_cells, mirror};
      detail::OzStencilFit fit{basis, potential_.data(), thermal, hnc};
      detail::OzStencilGram gram{};
      for (std::size_t i = 0; i < size; ++i) fit(i, gram);
      detail::OzStencilCoefficients weights;
      if (detail::fit_oz_stencil(gram, mirror ? 3 : 2, weights)) {
        detail::OzStencilTrial trial{fit, weights,
            has_long_range_ ? long_range_.direct.data() : nullptr, result_.c.data()};
        double largest = 0.0;
        for (std::size_t i = 0; i < size; ++i) trial(i, largest);
        projection_used = std::isfinite(largest) && largest <= gram.defect;
      }
    }
    if (!projection_used) for (std::size_t i = 0; i < size; ++i) {
      const double b = -potential_[i] / thermal;
      const double total = seeded ? stencil_direct(mode, mirror, center_seed_[i],
                                          mirror ? positive_seed_[i] : 0.0, b, hnc)
                                  : closure_excess(b, hnc);
      result_.c[i] = total - (has_long_range_ ? long_range_.direct[i] : 0.0);
    }
  }
  void seed_unsplit_direct(const std::vector<double>& seed) override {
    if(has_long_range_ || seed.size()!=size) throw std::invalid_argument("invalid unsplit OZ seed");
    result_.c=seed;
  }
  void response(const SolvationRequest &) override {
    // The long-range split is an algebraic decomposition of the full
    // direct correlation: c = c_sr + c_lr.  The OZ map must see the full
    // c, otherwise the response to the analytic Coulomb tail is silently
    // dropped (and neutral/ionic backends disagree).  CPU reference paths
    // have no reciprocal-space correction buffer, so restore c_lr in the
    // real-space input before applying the supplied susceptibility.
    std::vector<double> *input = &result_.c;
    if (has_long_range_) {
      std::copy(result_.c.begin(), result_.c.end(), response_c_.begin());
      for (std::size_t i = 0; i < size; ++i)
        response_c_[i] += long_range_.direct[i];
      input = &response_c_;
    }
    apply_chi(input->data(), result_.h.data());
    // The CPU reference applies the complete c (including c_lr) directly,
    // so χ*c already contains the corresponding total-correlation tail.
    // Do not add the analytic ionic h_lr a second time here; that field is
    // only needed when the reciprocal FFT path explicitly removes it from
    // the periodic product before inverse transforming.
    if (!xvv_k0_.empty())
      for (std::size_t site = 0; site < sites; ++site)
        for (std::size_t k = 0; k < cells; ++k)
          result_.h[site * cells + k] += xvv_k0_[site];
  }
  void apply_chi(double* c, double* h) override {
    if (radial)
      radial->apply(c, h);
    else
      for (std::size_t target = 0; target < sites; ++target)
        for (std::size_t k = 0; k < cells; ++k) {
          const std::size_t x = k % n, y = (k / n) % n, z = k / (n * n);
          double value = 0.0;
          for (std::size_t source = 0; source < sites; ++source)
            for (const auto &term : terms[target * sites + source]) {
              const std::size_t source_k =
                  (((z + n - term.z) % n) * n + (y + n - term.y) % n) * n +
                  (x + n - term.x) % n;
              value += term.weight * c[source * cells + source_k];
            }
          h[target * cells + k] = value;
        }
  }
  void closure(const SolvationRequest &request) override {
    const bool hnc = request.rism_closure == RismClosure::HNC;
    const double thermal = boltzmann_ev * request.solvent.temperature;
    result_.residual = 0.0;
    for (std::size_t i = 0; i < size; ++i) {
      const double total_c =
          result_.c[i] + (has_long_range_ ? long_range_.direct[i] : 0.0);
      const double indirect = result_.h[i] - total_c;
      update[i] = closure_excess(-potential_[i] / thermal + indirect, hnc) -
                  result_.h[i];
      if (!std::isfinite(update[i]))
        throw std::runtime_error("OZ fixed-point residual is non-finite");
      result_.residual = std::max(result_.residual, std::abs(update[i]));
    }
  }
  void mix(const SolvationRequest &) override {
    mixer.step(result_.c, update, result_.residual);
    mixer.diagnostics(result_);
  }
  Correlations finalize(const SolvationRequest &request, bool) override {
    if (has_long_range_ && !total_direct_restored_) {
      for (std::size_t i = 0; i < size; ++i)
        result_.c[i] += long_range_.direct[i];
      total_direct_restored_ = true;
    }
    auto &seed = stencil_point == Point::Center ? center_seed_ : positive_seed_;
    if (!seed.empty() && stencil_point != Point::Minus &&
        result_.residual <= request.convergence_threshold) {
      const bool projected = !center_direct_.empty();
      const bool indirect = projected || request.rism_iteration.hessian_seed == RismHessianSeed::ClosureTransport;
      if (projected)
        (stencil_point == Point::Center ? center_direct_ : positive_direct_) = result_.c;
      for (std::size_t i = 0; i < size; ++i)
        seed[i] = indirect ? result_.h[i] - result_.c[i] : result_.c[i];
    }
    return std::move(result_);
  }
};

#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
class FftOzWorkspace final : public detail::OzCorrelationWorkspace {
  using Exec = Kokkos::DefaultExecutionSpace;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
  using Complex = Kokkos::complex<double>;
  using Fields = Kokkos::View<Complex ****, Kokkos::LayoutRight>;
  using Kernels = Kokkos::View<Complex *****, Kokkos::LayoutRight>;
  // FFT aliases the solver's contiguous site-major real grids; the owning
  // rank-one views outlive both plans.
  using RealGrid = Kokkos::View<double ****, Kokkos::LayoutRight,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using RadialKernels = Kokkos::View<double *****, Kokkos::LayoutRight>;
  using RealField = Kokkos::View<double *>;
  using SourceTable = Kokkos::View<double **>;
  using SiteCharges = Kokkos::View<double *>;
  using ForwardPlan = KokkosFFT::Plan<Exec, RealGrid, Fields, 3>;
  using BackwardPlan = KokkosFFT::Plan<Exec, Fields, RealGrid, 3>;
  Exec execution_;
  std::size_t n_, cells_, sites_, size_;
  Kernels kernel_hat_;
  RadialKernels radial_hat_, resolvent_;
  double shift_{};
  bool radial_response_{false};
  std::size_t response_bytes_{0};
  Fields field_hat_, product_;
  RealField full_c_, convolution_;
  RealField c_, h_, update_, center_seed_, positive_seed_, center_direct_, positive_direct_;
  bool long_range_{false};
  bool total_direct_restored_{false};
  bool long_range_reciprocal_{false};
  bool long_range_ionic_{false};
  bool long_range_real_space_{false};
  SourceTable long_range_sources_;
  SiteCharges long_range_site_charges_;
  // Keep the analytic direct and total long-range spectra separately.  The
  // OZ map is evaluated with c_sr+c_lr; reciprocal ionic systems additionally
  // subtract h_lr before the inverse transform and add its analytic
  // real-space field back afterward.  The non-neutral real-space fallback
  // does not retain the unused h_lr field.
  Fields long_range_direct_hat_, long_range_total_hat_;
  RealField long_range_direct_, long_range_total_;
  Kokkos::View<double *> xvv_k0_;
  std::unique_ptr<ForwardPlan> forward_;
  std::unique_ptr<BackwardPlan> backward_;

  RealGrid fft_grid(const RealField &field) const {
    return RealGrid(field.data(), sites_, n_, n_, n_);
  }
  std::unique_ptr<detail::OzDevicePhysics> physics_;
  detail::OzDeviceMixing mixer_;

  bool periodic_coulomb_{false}, wca_cavity_{false}, pse2_{false};
  RealField external_;

  void construct_potential(const SolvationRequest &request) {
    if (wca_cavity_) {
      physics_->construct_potential<true>();
      return;
    }
    if (!periodic_coulomb_) {
      physics_->construct_potential({}, external_);
      return;
    }
    // Before initialization c and h are free scratch for the scalar Poisson solve.
    physics_->construct_potential(c_, external_);
    detail::periodic::correct(execution_, request, *physics_, c_, h_, fft_grid(h_),
                              fft_grid(convolution_), field_hat_, *forward_, *backward_, external_);
  }

  // In the bulk-density inner product chi is self-adjoint. For closure
  // slope A and D=1-A solve [I+D(chi-I)] z = D 1. Then the adjoint
  // weight on -beta du is A(1+z-chi z). No dense Jacobian or AO loop.
  void moment_adjoint(const SolvationRequest &q, const OzFieldResult *previous,
                      OzFieldResult &out) {
    const auto &liquid = q.solvent.rism_sites;
    if (std::none_of(liquid.begin(), liquid.end(), [](const auto &s) { return s.charge != 0.; })) {
      out.moment_gradient.assign(out.charge.size(), 0.);
      return;
    }
    // h is no longer needed. finish() left rho*g in the potential buffer.
    const auto z = h_, cz = convolution_, delta = update_, density = physics_->potential();
    const auto sites = physics_->sites();
    const auto cells = cells_, count = sites_;
    const bool pse2 = pse2_;
    if (previous && previous->adjoint_seed.size() == size_) {
      auto host = Kokkos::create_mirror_view(z);
      std::copy(previous->adjoint_seed.begin(), previous->adjoint_seed.end(), host.data());
      Kokkos::deep_copy(z, host);
    } else {
      Kokkos::deep_copy(execution_, z, 0.);
    }
    mixer_.reset();
    constexpr double invalid = std::numeric_limits<double>::infinity();
    for (;;) {
      apply_chi(z.data(), cz.data());
      ++out.adjoint_iterations;
      Kokkos::parallel_reduce("oz_moment_defect", Policy(execution_, 0, size_),
          KOKKOS_LAMBDA(std::size_t i, double &maximum) {
            const double g = density(i) / sites(i / cells).density;
            // On PSE-2's enhanced branch g = 1+x+x^2/2,
            // so dg/dx = 1+x = sqrt(2g-1), not the KH unit slope.
            const double a = g < 1. ? g : (pse2 ? Kokkos::sqrt(2.*g - 1.) : 1.);
            const double defect = (1. - a) * (1. - cz(i)) - a * z(i);
            delta(i) = a > 1. ? defect / a : defect;
            const double value = Kokkos::isfinite(defect) ? Kokkos::fabs(defect) : invalid;
            if (value > maximum) maximum = value;
          }, Kokkos::Max<double>(out.adjoint_residual));
      if (out.adjoint_residual <= q.convergence_threshold) break;
      if (!std::isfinite(out.adjoint_residual) || out.adjoint_iterations >= q.max_iterations) {
        std::ostringstream msg;
        msg << (pse2 ? "PSE-2" : "KH") << " moment adjoint did not converge, defect " << out.adjoint_residual
            << " (limit " << q.convergence_threshold << ")";
        throw std::runtime_error(msg.str());
      }
      mixer_.step(z, delta, out.adjoint_residual);
    }
    auto seed = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), z);
    out.adjoint_seed.assign(seed.data(), seed.data() + size_);
    const double scale = -std::pow(q.grid_spacing, 3) / (boltzmann_ev * q.solvent.temperature);
    RealField gradient("oz_moment_gradient", cells);
    Kokkos::parallel_for("oz_moment_pullback", Policy(execution_, 0, cells),
        KOKKOS_LAMBDA(std::size_t k) {
          double total = 0.;
          for (std::size_t s = 0; s < count; ++s) {
            const auto i = s * cells + k;
            const double rho = sites(s).density;
            const double slope = density(i) < rho ? density(i) :
                (pse2 ? rho * Kokkos::sqrt(2.*density(i)/rho - 1.) : rho);
            total += sites(s).charge * slope * (1. + z(i) - cz(i));
          }
          gradient(k) = scale * total;
        });
    if (periodic_coulomb_)
      gradient = detail::periodic::adjoint(execution_, n_, gradient, h_, fft_grid(h_),
                                           fft_grid(convolution_), field_hat_, *forward_, *backward_);
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gradient);
    if (!std::all_of(host.data(), host.data() + gradient.size(),
                     [](double x) { return std::isfinite(x); }))
      throw std::runtime_error("Nonfinite OZ moment gradient");
    out.moment_gradient.assign(host.data(), host.data() + gradient.size());
  }

public:
  void set_external_potential(const std::vector<double> &phi) {
    if (phi.size() != cells_ + (periodic_coulomb_ ? 18*n_*n_ : 0) ||
        !std::all_of(phi.begin(), phi.end(), [](double x) { return std::isfinite(x); }))
      throw std::invalid_argument("Expected one finite potential per grid cell");
    external_ = RealField("oz_qm_potential", phi.size());
    auto host = Kokkos::create_mirror_view(external_);
    std::copy(phi.begin(), phi.end(), host.data());
    Kokkos::deep_copy(external_, host);
  }

  OzFieldResult solve_field(const SolvationRequest &q,
                            const std::vector<double> &phi,
                            const OzFieldResult *previous, bool differentiate_moment) {
    set_external_potential(phi);
    auto fields = solve(q, false, previous ? &previous->direct : nullptr);
    if (!(fields.residual <= q.convergence_threshold)) {
      std::ostringstream msg;
      msg << "External-field " << (pse2_ ? "PSE-2" : "KH") << " did not converge, defect " << fields.residual
          << " (limit " << q.convergence_threshold << ")";
      throw std::runtime_error(msg.str());
    }
    // The periodic adjoint below overwrites h_ as FFT scratch.
    const double cubic = detail::oz_depletion_volume(
        execution_, h_, physics_->sites(), cells_, std::pow(q.grid_spacing, 3));
    // finish() replaces the potential by the closure density in place.
    auto charge = physics_->cell_charges(false);
    if (periodic_coulomb_)
      charge = detail::periodic::adjoint(execution_, n_, charge, h_, fft_grid(h_),
                                         fft_grid(convolution_), field_hat_, *forward_, *backward_);
    auto rho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), charge);
    auto c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), c_);
    const auto sites = physics_->sites();
    const auto direct = c_;
    const auto cells = cells_;
    double moment = 0.;
    Kokkos::parallel_reduce("oz_field_moment", Policy(execution_, 0, size_),
        KOKKOS_LAMBDA(std::size_t i, double &sum) {
          sum += sites(i / cells).density * direct(i);
        }, moment);
    moment *= std::pow(q.grid_spacing, 3);
    OzFieldResult result{fields.local_energy, moment, fields.residual, fields.iterations,
            {rho.data(), rho.data() + charge.size()}, {c.data(), c.data() + size_}, cubic};
    if (differentiate_moment)
      moment_adjoint(q, previous, result);
    return result;
  }

  void set_wca_sites(const std::vector<std::size_t> &indices) {
    physics_->set_wca_sites(indices);
  }

  // Invert each small shifted site block once. The sweep is in-place;
  // a reciprocal positive susceptibility has positive shifted pivots.
  void set_shift(double shift) {
    if (shift == 0.)
      return;
    if (!(shift > 0. && shift <= 1.))
      throw std::invalid_argument("OZ shift must be in [0,1]");
    shift_ = shift;
    const auto n = n_, nx = n / 2 + 1, s = sites_;
    resolvent_ = RadialKernels("oz_shifted_inverse", s, s, n, n, nx);
    const auto a = resolvent_;
    Kokkos::deep_copy(execution_, a, radial_hat_);
    int bad = 0;
    Kokkos::parallel_reduce(
        "oz_site_sweep", Policy(execution_, 0, n * n * nx),
        KOKKOS_LAMBDA(std::size_t p, int &failed) {
          if (failed < 0)
            failed = 0; // Max<int> starts at INT_MIN.
          const auto x = p % nx, y = p / nx % n, z = p / nx / n;
          for (std::size_t i = 0; i < s; ++i)
            a(i, i, z, y, x) += shift;
          for (std::size_t k = 0; k < s; ++k) {
            const double d = a(k, k, z, y, x);
            if (!(d > 0.) || !Kokkos::isfinite(d)) {
              failed = 1;
              return;
            }
            for (std::size_t i = 0; i < s; ++i)
              if (i != k) {
                const double f = a(i, k, z, y, x) / d;
                for (std::size_t j = 0; j < s; ++j)
                  if (j != k)
                    a(i, j, z, y, x) -= f * a(k, j, z, y, x);
                a(i, k, z, y, x) = -f;
              }
            for (std::size_t j = 0; j < s; ++j)
              if (j != k)
                a(k, j, z, y, x) /= d;
            a(k, k, z, y, x) = 1. / d;
          }
        },
        Kokkos::Max<int>(bad));
    if (bad)
      throw std::invalid_argument(
          "OZ shifted susceptibility has invalid pivot");
  }

  Correlations solve_shifted(const SolvationRequest &q) {
    prepare(q);
    // Iterate z = (chi + shift I)c. Recover h = z - shift c locally.
    // convolution_ is available as storage for z until the final true solve.
    const auto z = convolution_, c = c_, delta = update_;
    const auto potential = physics_->potential();
    const bool pse2 = pse2_;
    const double shift = shift_, thermal = boltzmann_ev * q.solvent.temperature;
    Kokkos::parallel_for(
        "oz_shift_seed", Policy(execution_, 0, size_),
        KOKKOS_LAMBDA(std::size_t i) { z(i) = shift * c(i); });
    const double inf = std::numeric_limits<double>::infinity();
    for (std::size_t it = 0;; ++it) {
      KokkosFFT::execute(*forward_, fft_grid(z), field_hat_);
      detail::apply_oz_response_spectrum(resolvent_, field_hat_, product_, n_,
                                         sites_, execution_);
      KokkosFFT::execute(*backward_, product_, fft_grid(c));
      if (it == q.max_iterations)
        break;
      double residual = 0.;
      Kokkos::parallel_reduce(
          "oz_shift_closure", Policy(execution_, 0, size_),
          KOKKOS_LAMBDA(std::size_t i, double &maximum) {
            const double h = z(i) - shift * c(i);
            const double arg = -potential(i) / thermal + (h - c(i));
            const double value = arg < 0. ? Kokkos::expm1(arg) : arg;
            const double enhanced = pse2 && arg > 0. ? arg : 0.;
            const double slope = arg < 0. ? 1. + value : 1. + enhanced;
            const double defect = (value - h) + .5 * enhanced * enhanced;
            // The core (slope zero) updates h; the KH enhanced branch
            // (unit slope) updates shift*c. Interpolate inverse step sizes.
            delta(i) = defect * shift / (slope + shift * (1. - slope));
            const double err =
                Kokkos::isfinite(defect) ? Kokkos::fabs(defect) : inf;
            if (err > maximum)
              maximum = err;
          },
          Kokkos::Max<double>(residual));
      if (!std::isfinite(residual))
        throw std::runtime_error("Shifted OZ iteration diverged");
      result_.iterations = it + 1;
      if (residual <= q.convergence_threshold)
        break;
      mixer_.step(z, delta, residual, true);
    }
    // Never accept a transformed residual. Check the original OZ and closure.
    response(q);
    closure(q);
    return finalize(q, false);
  }

  OzPeriodicWork periodic_work(const SolvationRequest &q,
                               const OzTailCorrection &tail,
                               std::vector<double> *closure_density = nullptr) {
    const auto fields = shift_ ? solve_shifted(q) : solve(q, false);
    if (!(fields.residual <= q.convergence_threshold)) {
      std::ostringstream msg;
      msg << (pse2_ ? "PSE-2" : "KH") << " work failed after " << fields.iterations
          << " iterations; unmixed closure defect=" << fields.residual;
      throw std::runtime_error(msg.str());
    }
    const auto sites = physics_->sites();
    const auto h = h_, c = c_;
    const auto cells = cells_, count = sites_;
    double moment = 0., cube = 0., entropy = 0.;
    Kokkos::parallel_reduce("oz_work_moments", Policy(execution_, 0, cells),
        KOKKOS_LAMBDA(std::size_t k, double &m, double &v, double &e) {
          double rho = 0., deficit = 0.;
          for (std::size_t s = 0; s < count; ++s) {
            const auto i = s*cells + k;
            const double w = sites(s).density;
            m += w*c(i);
            deficit -= w*h(i);
            rho += w;
          }
          deficit /= rho;
          v += deficit*deficit*deficit;
          e += detail::entropy_deficit(deficit);
        }, Kokkos::Sum<double>(moment), Kokkos::Sum<double>(cube),
           Kokkos::Sum<double>(entropy));
    if (closure_density) {
      // finish() reuses the potential allocation for the physical density.
      auto rho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), physics_->potential());
      closure_density->assign(rho.data(), rho.data() + size_);
    }
    const double dv = std::pow(q.grid_spacing, 3);
    return {fields.local_energy + tail.energy, dv*moment + tail.direct_moment,
            dv*cube, dv*entropy, fields.iterations, fields.residual};
  }

  void copy_resolvent(std::vector<double> &out) {
    // Direct nonlinear iteration still admits a shifted response preconditioner.
    if (!shift_) set_shift(.25);
    auto view = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), resolvent_);
    out.assign(view.data(), view.data() + view.size());
  }

  void enable_pse2() { pse2_ = true; }

  void enable_wca_cavity() { wca_cavity_ = true; }

  void enable_periodic_coulomb(const SolvationRequest &request, bool external = false) {
    detail::periodic::validate(request, external);
    periodic_coulomb_ = true;
  }

  detail::two_grid::Level level(const SolvationRequest *fine = nullptr) {
    if (fine)
      construct_potential(*fine);
    return {*this, c_, h_, physics_->potential(), update_, convolution_, mixer_};
  }

  explicit FftOzWorkspace(const SolvationRequest &request, bool fp32_history)
      : n_(std::max<std::size_t>(request.grid_points, 4)), cells_(n_ * n_ * n_),
        sites_(request.solvent.rism_sites.size()), size_(sites_ * cells_) {
    const std::size_t n = n_, cells = cells_, sites = sites_, size = size_;
    const auto execution = execution_;
    const std::size_t nx = n / 2 + 1;
    radial_response_ = detail::has_radial_response(request.solvent);
    if (radial_response_) {
      radial_hat_ = RadialKernels("oz_radial_chi_hat", sites, sites, n, n, nx);
      detail::fill_oz_radial_spectrum(request, radial_hat_, 0, execution);
      response_bytes_ =
          detail::oz_spectrum_bytes(radial_hat_.span(), sizeof(double));
    } else {
      kernel_hat_ = Kernels("oz_chi_hat", sites, sites, n, n, nx);
      const auto kernel_hat = kernel_hat_;
      response_bytes_ =
          detail::oz_spectrum_bytes(kernel_hat.span(), sizeof(Complex));
      RadialKernels kernel("oz_chi", sites, sites, n, n, n);
      auto host_kernel = Kokkos::create_mirror_view(kernel);
      for (std::size_t target = 0; target < sites; ++target)
        for (std::size_t source = 0; source < sites; ++source)
          for (std::size_t k = 0; k < cells; ++k)
            host_kernel(target, source, k / (n * n), (k / n) % n, k % n) =
                request.solvent.rism_bulk_susceptibility
                    [(target * sites + source) * cells + k];
      Kokkos::deep_copy(kernel, host_kernel);
      KokkosFFT::Plan<Exec, RadialKernels, Kernels, 3> kernel_plan(
          execution, kernel, kernel_hat, KokkosFFT::Direction::forward,
          KokkosFFT::axis_type<3>{-3, -2, -1});
      KokkosFFT::execute(kernel_plan, kernel, kernel_hat);
      execution.fence("OZ susceptibility transform complete");
    }
    if (needs_stencil_fields(request)) {
      if (request.rism_iteration.hessian_seed == RismHessianSeed::ProjectedClosure) {
        center_direct_ = RealField("oz_stencil_center_c",size);
        positive_direct_ = RealField("oz_stencil_positive_c",size);
      }
      center_seed_ = RealField("oz_stencil_center", size);
      if (request.rism_iteration.hessian_seed != RismHessianSeed::CopyDirect)
        positive_seed_ = RealField("oz_stencil_plus", size);
    }
    c_ = RealField("oz_c", size);
    convolution_ = RealField("oz_h_fft", size);
    field_hat_ = Fields("oz_c_hat", sites, n, n, nx);
    product_ = Fields("oz_h_hat", sites, n, n, nx);
    const KokkosFFT::axis_type<3> axes{-3, -2, -1};
    forward_ = std::make_unique<ForwardPlan>(
        execution, fft_grid(c_), field_hat_, KokkosFFT::Direction::forward, axes);
    backward_ = std::make_unique<BackwardPlan>(
        execution, product_, fft_grid(convolution_),
        KokkosFFT::Direction::backward, axes);
    long_range_ = detail::oz_long_range_enabled(request);
    if (long_range_) {
      const auto metadata =
          detail::make_oz_long_range_metadata(request, n_);
      // A non-neutral solute cannot use the reciprocal k=0 representation.
      // Its real-space fallback applies chi to the complete c field, so the
      // analytic screened h tail is neither subtracted nor added back.  Do
      // not retain a second full grid for that unused field.
      long_range_reciprocal_ =
          detail::oz_long_range_reciprocal_allowed(metadata);
      long_range_ionic_ =
          request.rism_long_range_treatment ==
              RismLongRangeTreatment::IonicSolvent &&
          long_range_reciprocal_;
      long_range_sources_ = SourceTable("oz_long_range_sources",
                                        metadata.sources.size(), 4);
      long_range_site_charges_ = SiteCharges("oz_long_range_site_charges",
                                             sites);
      auto host_charges =
          Kokkos::create_mirror_view(long_range_site_charges_);
      for (std::size_t site = 0; site < sites; ++site)
        host_charges(site) = request.solvent.rism_sites[site].charge;
      Kokkos::deep_copy(execution_, long_range_site_charges_, host_charges);
      long_range_direct_ = RealField("oz_long_range_direct", size);
      if (long_range_reciprocal_) {
        long_range_direct_hat_ =
            Fields("oz_long_range_direct_hat", sites, n, n, nx);
      } else {
        full_c_ = RealField("oz_full_c", size);
      }
      if (long_range_ionic_) {
        long_range_total_hat_ =
            Fields("oz_long_range_total_hat", sites, n, n, nx);
        long_range_total_ = RealField("oz_long_range_total", size);
      }
    }
    const auto xvv_k0 = detail::make_oz_xvv_k0_correction(request, n_);
    if (!xvv_k0.empty()) {
      xvv_k0_ = Kokkos::View<double *>("oz_xvv_k0", sites);
      auto host_k0 = Kokkos::create_mirror_view(xvv_k0_);
      for (std::size_t site = 0; site < sites; ++site)
        host_k0(site) = xvv_k0[site];
      Kokkos::deep_copy(execution_, xvv_k0_, host_k0);
    }
    physics_ =
        std::make_unique<detail::OzDevicePhysics>(request, 0, n, execution);
    h_ = RealField("oz_h", size);
    update_ = RealField("oz_update", size);
    mixer_.initialize(request, size, false, execution_, fp32_history);
  }

  void apply_chi(double* c, double* h) override {
    // Same k-space arrays and preplanned transforms as the nonlinear solve;
    // unlike response(), a derivative of the uniform charge term is not added.
    RealGrid input(c, sites_, n_, n_, n_), output(h, sites_, n_, n_, n_);
    KokkosFFT::execute(*forward_, input, field_hat_);
    if (radial_response_)
      detail::apply_oz_response_spectrum(radial_hat_,field_hat_,product_,n_,sites_,execution_);
    else
      detail::apply_oz_response_spectrum(kernel_hat_,field_hat_,product_,n_,sites_,execution_);
    KokkosFFT::execute(*backward_, product_, output);
  }

  void update_long_range(const SolvationRequest &request) {
    if (!long_range_)
      return;
    const auto metadata =
        detail::make_oz_long_range_metadata(request, n_);
    if (metadata.sources.size() != long_range_sources_.extent(0))
      throw std::invalid_argument(
          "OZ long-range source count changed within a workspace");
    auto host_sources = Kokkos::create_mirror_view(long_range_sources_);
    for (std::size_t source = 0; source < metadata.sources.size(); ++source) {
      host_sources(source, 0) = metadata.sources[source].x;
      host_sources(source, 1) = metadata.sources[source].y;
      host_sources(source, 2) = metadata.sources[source].z;
      host_sources(source, 3) = metadata.charges[source];
    }
    Kokkos::deep_copy(execution_, long_range_sources_, host_sources);
    const bool reciprocal =
        detail::oz_long_range_reciprocal_allowed(metadata);
    if (reciprocal != long_range_reciprocal_)
      throw std::invalid_argument(
          "OZ long-range charge neutrality changed within a workspace");
    if (!reciprocal) {
      long_range_real_space_ = true;
      fill_oz_long_range_real_fields(
          long_range_sources_, long_range_site_charges_, long_range_direct_,
          long_range_total_, metadata, request.grid_spacing, execution_);
      execution_.fence("OZ non-neutral long-range fields complete");
      return;
    }
    long_range_real_space_ = false;
    fill_oz_long_range_spectrum(
        long_range_sources_, long_range_site_charges_, long_range_direct_hat_,
        metadata, request.grid_spacing, false, execution_);
    // Multidimensional C2R is allowed to overwrite its input. Keep the
    // analytic spectra intact for every iteration; product_ is disposable.
    Kokkos::deep_copy(execution_, product_, long_range_direct_hat_);
    KokkosFFT::execute(*backward_, product_, fft_grid(long_range_direct_));
    if (long_range_ionic_) {
      fill_oz_long_range_spectrum(
          long_range_sources_, long_range_site_charges_, long_range_total_hat_,
          metadata, request.grid_spacing, true, execution_);
      Kokkos::deep_copy(execution_, product_, long_range_total_hat_);
      KokkosFFT::execute(*backward_, product_, fft_grid(long_range_total_));
    }
    execution_.fence("OZ long-range fields complete");
  }

  RismOzResponsePath response_path() const override {
    return RismOzResponsePath::BatchedFFT;
  }
  RismOzStageData snapshot() const override {
    RismOzStageData data;
    // Kokkos workspaces keep c/h resident in the execution space between
    // stages. Fence and copy them here so task adapters receive the actual current
    // fields instead of the empty result_ vectors initialized by prepare().
    auto host_c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), c_);
    auto host_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), h_);
    data.direct_correlation.resize(size_);
    data.total_correlation.resize(size_);
    for (std::size_t i = 0; i < size_; ++i) {
      data.direct_correlation[i] = host_c(i);
      data.total_correlation[i] = host_h(i);
    }
    data.iterations = result_.iterations;
    data.residual = result_.residual;
    return data;
  }
  void prepare(const SolvationRequest &request) override {
    const std::size_t n = n_, size = size_;
    const bool hnc = request.rism_closure == RismClosure::HNC;
    const double thermal = boltzmann_ev * request.solvent.temperature;
    mixer_.reset();
    const auto c = c_;
    physics_->update_geometry(request);
    construct_potential(request);
    update_long_range(request);
    const auto long_range_direct = long_range_direct_;
    const bool has_long_range = long_range_;
    const auto potential = physics_->potential();
    const auto mode = request.rism_iteration.hessian_seed;
    const auto center_seed = center_seed_, positive_seed = positive_seed_;
    const bool seeded = center_seed.extent(0) != 0 && stencil_point != Point::Center;
    const bool mirror = stencil_point == Point::Minus && positive_seed.extent(0) != 0;
    projection_used = false;
    if (seeded && mode == RismHessianSeed::ProjectedClosure) {
      detail::OzStencilBasis basis{center_direct_.data(), center_seed.data(),
          positive_direct_.data(), positive_seed.data(), n, stencil_stride,
          inverse_displacement_cells, mirror};
      detail::OzStencilFit fit{basis, potential.data(), thermal, hnc};
      detail::OzStencilGram gram{};
      Kokkos::parallel_reduce("oz_stencil_fit", Policy(execution_, 0, size), fit, gram);
      detail::OzStencilCoefficients weights;
      if (detail::fit_oz_stencil(gram, mirror ? 3 : 2, weights)) {
        detail::OzStencilTrial trial{fit, weights,
            has_long_range ? long_range_direct.data() : nullptr, c.data()};
        double largest = 0.0;
        Kokkos::parallel_reduce("oz_stencil_check", Policy(execution_,0,size), trial,
                                Kokkos::Max<double>(largest));
        projection_used = std::isfinite(largest) && largest <= gram.defect;
      }
    }
    if (!projection_used) Kokkos::parallel_for(
        "oz_initialize_c", Policy(execution_, 0, size), KOKKOS_LAMBDA(std::size_t i) {
          const double argument = -potential(i) / thermal;
          const double total = seeded
              ? stencil_direct(mode, mirror, center_seed(i),
                               mirror ? positive_seed(i) : 0.0, argument, hnc)
              : (hnc || argument < 0.0 ? Kokkos::expm1(argument) : argument);
          c(i) = total - (has_long_range ? long_range_direct(i) : 0.0);
        });
    // h/update are not written until Response/Closure. Initialize them so a
    // host snapshot taken immediately after Potential is deterministic.
    Kokkos::deep_copy(execution_, h_, 0.0);
    Kokkos::deep_copy(execution_, update_, 0.0);
    result_ = {};
    total_direct_restored_ = false;
    result_.z_extent = n;
    result_.response_spectrum_bytes = response_bytes_;
    result_.long_range_path =
        !long_range_
            ? RismLongRangePath::Disabled
            : (long_range_real_space_ ? RismLongRangePath::RealSpaceAsymptotic
                                       : RismLongRangePath::ReciprocalFFT);
    execution_.fence("OZ potential and initial correlation phase complete");
  }
  void seed_unsplit_direct(const std::vector<double>& seed) override {
    if(long_range_ || seed.size()!=size_) throw std::invalid_argument("invalid unsplit OZ seed");
    auto host=Kokkos::create_mirror_view(c_);
    std::copy(seed.begin(),seed.end(),host.data());
    Kokkos::deep_copy(c_,host);
  }
  void response(const SolvationRequest &) override {
    const std::size_t n = n_, sites = sites_;
    const auto input = long_range_real_space_ ? full_c_ : c_;
    if (long_range_real_space_) {
      const auto c = c_, direct = long_range_direct_;
      Kokkos::parallel_for(
          "oz_full_c", Policy(execution_, 0, size_), KOKKOS_LAMBDA(std::size_t i) {
            input(i) = c(i) + direct(i);
          });
    }
    KokkosFFT::execute(*forward_, fft_grid(input), field_hat_);
    const auto field_hat = field_hat_, product = product_;
    if (long_range_reciprocal_) {
      const auto direct = long_range_direct_hat_;
      Kokkos::parallel_for(
          "oz_add_long_range_direct_spectrum",
          Policy(execution_, 0, field_hat.size()), KOKKOS_LAMBDA(std::size_t i) {
            field_hat.data()[i] += direct.data()[i];
          });
    }
    if (radial_response_)
      detail::apply_oz_response_spectrum(radial_hat_, field_hat, product, n,
                                         sites, execution_);
    else
      detail::apply_oz_response_spectrum(kernel_hat_, field_hat, product, n,
                                         sites, execution_);
    if (long_range_ionic_) {
      const auto total = long_range_total_hat_;
      Kokkos::parallel_for(
          "oz_subtract_long_range_total_spectrum",
          Policy(execution_, 0, product.size()), KOKKOS_LAMBDA(std::size_t i) {
            product.data()[i] -= total.data()[i];
          });
    }
    KokkosFFT::execute(*backward_, product_, fft_grid(convolution_));
    execution_.fence("OZ response phase complete");
  }
  void closure(const SolvationRequest &request) override {
    const std::size_t cells = cells_, size = size_;
    const bool hnc = request.rism_closure == RismClosure::HNC;
    const double thermal = boltzmann_ev * request.solvent.temperature;
    const auto c = c_, h = h_, update = update_;
    const auto convolution = convolution_;
    const auto potential = physics_->potential();
    const auto long_range_direct = long_range_direct_;
    const auto long_range_total = long_range_total_;
    const auto xvv_k0 = xvv_k0_;
    const bool has_long_range = long_range_;
    const bool has_ionic_long_range = long_range_ionic_;
    const bool has_long_range_real_space = long_range_real_space_;
    const bool pse2 = pse2_;
    double residual = 0.0;
    const double invalid = std::numeric_limits<double>::infinity();
    Kokkos::parallel_reduce(
        "oz_closure_residual", Policy(execution_, 0, size),
        KOKKOS_LAMBDA(std::size_t i, double &maximum) {
          h(i) = convolution(i);
          if (has_ionic_long_range && !has_long_range_real_space)
            h(i) += long_range_total(i);
          if (xvv_k0.extent(0) != 0)
            h(i) += xvv_k0(i / cells);
          const double total_c =
              c(i) + (has_long_range ? long_range_direct(i) : 0.0);
          const double indirect = h(i) - total_c;
          const double argument = -potential(i) / thermal + indirect;
          const double excess =
              hnc || argument < 0.0 ? Kokkos::expm1(argument) : argument;
          // Invert the local enhanced-branch slope for mixing only. The
          // stopping criterion remains the actual unmixed density defect.
          double defect = excess - h(i);
          if (pse2 && argument > 0.0) {
            defect += 0.5 * argument * argument;
            update(i) = defect / (1.0 + argument);
          } else {
            update(i) = defect;
          }
          const double value =
              Kokkos::isfinite(defect) ? Kokkos::fabs(defect) : invalid;
          if (value > maximum)
            maximum = value;
        },
        Kokkos::Max<double>(residual));
    if (!std::isfinite(residual))
      throw std::runtime_error("OZ FFT closure or correlation diverged");
    result_.residual = residual;
    execution_.fence("OZ closure phase complete");
  }
  void mix(const SolvationRequest &) override {
    mixer_.step(c_, update_, result_.residual);
    mixer_.diagnostics(result_);
    execution_.fence("OZ mixing phase complete");
  }
  Correlations finalize(const SolvationRequest &request,
                         bool export_fields) override {
    const std::size_t size = size_;
    const auto c = c_, h = h_;
    const auto long_range_direct = long_range_direct_;
    if (result_.residual > request.convergence_threshold)
      return std::move(result_);
    if (long_range_ && !total_direct_restored_) {
      Kokkos::parallel_for(
          "oz_export_total_direct", Policy(execution_, 0, size),
          KOKKOS_LAMBDA(std::size_t i) { c(i) += long_range_direct(i); });
      execution_.fence("OZ long-range direct correlation restored");
      total_direct_restored_ = true;
    }
    const auto seed = stencil_point == Point::Center ? center_seed_ : positive_seed_;
    if (seed.extent(0) != 0 && stencil_point != Point::Minus) {
      const bool projected = center_direct_.extent(0) != 0;
      const bool indirect = projected || request.rism_iteration.hessian_seed == RismHessianSeed::ClosureTransport;
      if (projected)
        Kokkos::deep_copy(execution_, stencil_point == Point::Center ? center_direct_ : positive_direct_, c);
      Kokkos::parallel_for("oz_retain_stencil_seed", Policy(execution_, 0, size),
          KOKKOS_LAMBDA(std::size_t i) { seed(i) = indirect ? h(i) - c(i) : c(i); });
    }
    physics_->finish(c, h, xvv_k0_, result_, export_fields, pse2_);
    execution_.fence("OZ thermodynamics and force phase complete");
    if (export_fields)
      result_.reaction_potential = physics_->reaction_potential(request, false);
    if (!export_fields)
      return std::move(result_);
    auto host_c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), c);
    auto host_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), h);
    result_.c.resize(size);
    result_.h.resize(size);
    for (std::size_t i = 0; i < size; ++i) {
      result_.c[i] = host_c(i);
      result_.h[i] = host_h(i);
    }
    execution_.fence("OZ correlation export phase complete");
    return std::move(result_);
  }
};

#endif

std::vector<Vec3> oz_gradient(const SolvationRequest &request,
                              const std::vector<double> &density,
                              std::size_t begin_cell, std::size_t cells) {
  const double volume = std::pow(request.grid_spacing, 3);
  std::vector<Vec3> gradient(request.molecule.atoms.size());
  for (std::size_t atom_index = 0; atom_index < gradient.size(); ++atom_index) {
    const auto &atom = request.molecule.atoms[atom_index];
    const double charge = !request.electrostatic_sources.empty() ? 0.0
                          : !request.electron_density.empty()
                              ? static_cast<double>(atom.atomic_number)
                              : atom.charge;
    for (std::size_t k = 0; k < cells; ++k) {
      const Vec3 d = grid_position(request, begin_cell + k) - atom.position;
      const double radius = std::hypot(d.x, d.y, d.z);
      if (radius <= request.rism_minimum_distance)
        continue;
      for (std::size_t site_index = 0;
           site_index < request.solvent.rism_sites.size(); ++site_index) {
        const auto &site = request.solvent.rism_sites[site_index];
        double derivative_over_radius = coulomb_ev_angstrom * charge *
                                        site.charge /
                                        (radius * radius * radius);
        if (atom.rism_lj_epsilon > 0.0 && site.lj_epsilon > 0.0) {
          const double epsilon =
              std::sqrt(atom.rism_lj_epsilon) * std::sqrt(site.lj_epsilon);
          const double ratio =
              (0.5 * atom.rism_lj_sigma + 0.5 * site.lj_sigma) / radius;
          const double square = ratio * ratio, sixth = square * square * square;
          derivative_over_radius +=
              24.0 * epsilon * sixth * (2.0 * sixth - 1.0) / (radius * radius);
        }
        gradient[atom_index] += d * (density[site_index * cells + k] * volume *
                                     derivative_over_radius);
      }
    }
    const auto &value = gradient[atom_index];
    if (!std::isfinite(value.x) || !std::isfinite(value.y) ||
        !std::isfinite(value.z))
      throw std::runtime_error("OZ solvation gradient overflow");
  }
  return gradient;
}
} // namespace

namespace detail {
std::vector<Vec3> oz_gradient_from_density(const SolvationRequest &request,
                                           const std::vector<double> &density,
                                           std::size_t sites) {
  validate_request(request);
  validate_rism_request(request);
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  if (sites != request.solvent.rism_sites.size() ||
      density.size() != sites * n * n * n)
    throw std::invalid_argument(
        "OZ force requires the complete site-major density");
  for (double value : density)
    if (!std::isfinite(value) || value < 0.0)
      throw std::invalid_argument(
          "OZ force density must be finite and nonnegative");
#ifdef LIBSOLVENT_HAS_KOKKOS
  if (use_kokkos(request.parallel)) {
    OzDevicePhysics physics(request, 0, n);
    const auto field = physics.potential();
    auto host = Kokkos::create_mirror_view(field);
    for (std::size_t i = 0; i < density.size(); ++i)
      host(i) = density[i];
    Kokkos::deep_copy(field, host);
    return physics.gradient(field);
  }
#endif
  return oz_gradient(request, density, 0, n * n * n);
}
} // namespace detail

namespace {
SolvationResult evaluate_oz_request(const SolvationRequest &request,
                                    detail::OzCorrelationWorkspace &workspace,
                                    bool export_fields,
                                    Correlations *prepared = nullptr) {
  const bool distributed = request.parallel.backend == ParallelBackend::MPI ||
                           (request.parallel.backend == ParallelBackend::Auto &&
                            mpi_runtime_initialized());
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const double volume = std::pow(request.grid_spacing, 3),
               thermal = boltzmann_ev * request.solvent.temperature;
  Correlations correlations = prepared ? std::move(*prepared)
                                      : workspace.solve(request, export_fields);
  if (correlations.residual > request.convergence_threshold) {
    std::ostringstream message;
    message << "OZ did not converge after " << correlations.iterations
            << " iterations; unmixed closure defect=" << correlations.residual;
    throw std::runtime_error(message.str());
  }
  SolvationResult result;
  result.iterations = correlations.iterations;
  result.residual = correlations.residual;
  result.rism_acceleration_steps = correlations.acceleration_steps;
  result.rism_history_restarts = correlations.history_restarts;
  result.rism_response_spectrum_bytes = correlations.response_spectrum_bytes;
  result.rism_long_range_path = correlations.long_range_path;
  result.global_grid_points = n;
  result.grid_center = request.rism_grid_center;
  result.grid_z_begin = correlations.z_begin;
  result.grid_z_extent = correlations.z_extent;
  result.distributed = distributed;
  result.density_site_count = request.solvent.rism_sites.size();
  bool valid_density = true;
  bool allocated = true;
  try {
    if (correlations.device_physics)
      result.solvent_density = std::move(correlations.density);
    else
      result.solvent_density.resize(correlations.c.size());
  } catch (const std::exception &) {
    allocated = false;
  }
  detail::oz_collective_status(allocated, distributed,
                               "OZ result allocation failed on a rank");
  const std::size_t local_cells = correlations.z_extent * n * n;
  std::vector<double> fallback_potential;
  const std::vector<double> *potential = workspace.prepared_host_potential();
  std::vector<double> k0_charge_derivative;
  std::vector<double> xvv_k0;
  bool prepared_potential = true;
  try {
    xvv_k0 = detail::make_oz_xvv_k0_correction(request, n);
    if (!correlations.device_physics) {
      if (!potential) {
        fallback_potential = interaction_potential(
            request, correlations.z_begin * n * n, local_cells);
        potential = &fallback_potential;
      }
      if (potential->size() != correlations.c.size())
        throw std::runtime_error("OZ prepared potential shape mismatch");
      k0_charge_derivative =
          detail::make_oz_xvv_k0_charge_derivative(request, n);
    }
  } catch (const std::exception &) {
    prepared_potential = false;
  }
  detail::oz_collective_status(
      prepared_potential, distributed,
      "OZ final density or k=0 potential preparation failed on a rank");
  double local_k0_reaction_shift = correlations.local_k0_reaction_shift;
  if (correlations.device_physics)
    result.energy = correlations.local_energy;
  else
    for (std::size_t site = 0; site < result.density_site_count; ++site)
      for (std::size_t k = 0; k < local_cells; ++k) {
        const std::size_t i = site * local_cells + k;
        const double h = correlations.h[i], c = correlations.c[i];
        const double bulk = request.solvent.rism_sites[site].bulk_density;
        const double density_tolerance =
            std::max(request.convergence_threshold,
                     64.0 * std::numeric_limits<double>::epsilon());
        if (!std::isfinite(h) || !std::isfinite(c) ||
            h < -1.0 - density_tolerance) {
          valid_density = false;
          continue;
        }
        // The converged closure gives 1+h, but forming that difference at a
        // repulsive core amplifies the remaining closure defect in forces.
        // Evaluate g directly: expm1(argument)+1 would lose small positive g.
        // c is already the complete direct correlation, including any tail.
        const double argument = -(*potential)[i] / thermal + (h - c);
        const double g = request.rism_closure == RismClosure::HNC ||
                                 argument < 0.0
                             ? std::exp(argument)
                             : 1.0 + argument;
        result.solvent_density[i] = bulk * g;
        if (!std::isfinite(result.solvent_density[i])) {
          valid_density = false;
          continue;
        }
        result.energy += thermal * bulk * volume *
            detail::oz_energy_integrand(h, c, xvv_k0.empty() ? 0.0 : xvv_k0[site],
                                        argument, g, request.rism_closure == RismClosure::HNC,
                                        request.rism_iteration.stationary_energy);
        if (!k0_charge_derivative.empty() && k0_charge_derivative[site] != 0.0)
          local_k0_reaction_shift -=
              thermal * bulk * volume * c * k0_charge_derivative[site];
      }
  detail::oz_collective_status(
      valid_density, distributed,
      "OZ solution has invalid correlations or negative density on a rank");
  detail::oz_collective_status(std::isfinite(result.energy), distributed,
                               "OZ local free energy overflow");
  if (request.rism_apply_xvv_k0_correction)
    detail::oz_collective_status(std::isfinite(local_k0_reaction_shift), distributed,
                                 "OZ local k=0 reaction potential overflow");
  result.energy = detail::oz_global_sum(result.energy, distributed);
  if (!std::isfinite(result.energy))
    throw std::runtime_error("OZ global free energy overflow");
  if (export_fields && !request.reaction_potential_points.empty()) {
    if (correlations.device_physics)
      result.reaction_potential = std::move(correlations.reaction_potential);
    else {
      std::vector<double> charges;
      bool valid = true;
      try {
        charges.resize(local_cells);
        for (std::size_t k = 0; k < local_cells; ++k) {
          double charge = 0.0;
          for (std::size_t site = 0; site < result.density_site_count; ++site)
            charge += request.solvent.rism_sites[site].charge *
                      result.solvent_density[site * local_cells + k];
          charges[k] = volume * charge;
          if (!std::isfinite(charges[k]))
            valid = false;
        }
      } catch (const std::exception &) {
        valid = false;
      }
      detail::reaction_collective_status(
          valid, distributed,
          "OZ reaction charge preparation failed on a rank");
      result.reaction_potential = detail::sample_cpu_reaction_potential(
          request.reaction_potential_points, local_cells,
          [&](std::size_t k) {
            const Vec3 point =
                grid_position(request, correlations.z_begin * n * n + k);
            return detail::ReactionCharge{point.x, point.y, point.z,
                                          charges[k]};
          },
          request.rism_minimum_distance, distributed);
    }
    if (request.rism_apply_xvv_k0_correction) {
      // At a converged KH/HNC solution with h=chi*c+b(Q), reciprocity gives
      // d(mu)=sum(rho*g*du)-kT*sum(rho*c*db). The second term is a uniform
      // charge-feedback potential, not half the explicit -b*c energy term.
      const double shift =
          detail::oz_global_sum(local_k0_reaction_shift, distributed);
      bool finite_feedback = std::isfinite(shift);
      for (double &value : result.reaction_potential) {
        value += shift;
        finite_feedback = finite_feedback && std::isfinite(value);
      }
      detail::reaction_collective_status(
          finite_feedback, distributed,
          "OZ k=0 reaction potential correction failed on a rank");
    }
  }
  if (request.derivatives != DerivativeLevel::Energy) {
    bool valid_gradient = true;
    std::vector<double> flat;
    try {
      result.gradient =
          correlations.device_physics
              ? std::move(correlations.local_gradient)
              : oz_gradient(request, result.solvent_density,
                            correlations.z_begin * n * n, local_cells);
      if (distributed) {
        if (result.gradient.size() > flat.max_size() / 3)
          throw std::length_error(
              "OZ gradient size exceeds the addressable range");
        flat.resize(3 * result.gradient.size());
        for (std::size_t i = 0; i < result.gradient.size(); ++i) {
          flat[3 * i] = result.gradient[i].x;
          flat[3 * i + 1] = result.gradient[i].y;
          flat[3 * i + 2] = result.gradient[i].z;
        }
      }
    } catch (const std::exception &) {
      valid_gradient = false;
    }
    detail::oz_collective_status(valid_gradient, distributed,
                                 "OZ gradient construction failed on a rank");
    if (distributed) {
      detail::oz_global_sum(flat, true);
      for (std::size_t i = 0; i < result.gradient.size(); ++i) {
        result.gradient[i] = {flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]};
        if (!std::isfinite(flat[3 * i]) || !std::isfinite(flat[3 * i + 1]) ||
            !std::isfinite(flat[3 * i + 2]))
          throw std::runtime_error("OZ global solvation gradient overflow");
      }
    }
  }
  if (request.derivatives == DerivativeLevel::Hessian) {
    const std::size_t atoms = request.molecule.atoms.size();
    const auto maximum = std::vector<double>().max_size();
    const bool representable =
        atoms <= maximum / 3 &&
        (atoms == 0 || 3 * atoms <= maximum / (3 * atoms));
    detail::oz_collective_status(
        representable, distributed,
        "OZ Hessian size exceeds a rank's addressable range");
    const std::size_t degrees = 3 * atoms;
    bool allocated_hessian = true;
    try {
      result.hessian.resize(degrees * degrees);
    } catch (const std::exception &) {
      allocated_hessian = false;
    }
    detail::oz_collective_status(allocated_hessian, distributed,
                                 "OZ Hessian allocation failed on a rank");
    constexpr double step = 2e-4;
    std::unique_ptr<SolvationRequest> displaced;
    bool copied = true;
    try {
      if (degrees != 0)
        displaced = std::make_unique<SolvationRequest>(request);
    } catch (const std::exception &) {
      copied = false;
    }
    detail::oz_collective_status(copied, distributed,
                                 "OZ Hessian request copy failed on a rank");
    if (displaced) {
      displaced->derivatives = DerivativeLevel::Gradient;
      displaced->reaction_potential_points.clear();
    }
    auto coordinate = [](Vec3 &v, std::size_t axis) -> double & {
      return axis == 0 ? v.x : axis == 1 ? v.y : v.z;
    };
    // A restarted stage program must begin from the central geometry again.
    struct RestoreCenter {
      detail::OzCorrelationWorkspace &ws;
      ~RestoreCenter() { ws.stencil_point = Point::Center; }
    } restore{workspace};
    for (std::size_t column = 0; column < degrees; ++column) {
      double &position = coordinate(
          displaced->molecule.atoms[column / 3].position, column % 3);
      const double original = position, plus = original + step,
                   minus = original - step;
      detail::oz_collective_status(
          std::isfinite(plus) && std::isfinite(minus) && plus > original &&
              minus < original,
          distributed,
          "OZ Hessian displacement is not representable at an atom coordinate");
      auto gradient = [&](double at, Point side, std::size_t &iterations) {
        position = at;
        workspace.stencil_point = side;
        workspace.stencil_stride = column % 3 == 0 ? 1 : column % 3 == 1 ? n : n*n;
        workspace.inverse_displacement_cells = request.grid_spacing / step;
        auto perturbed = evaluate_oz_request(*displaced, workspace, false);
        iterations += perturbed.iterations;
        result.rism_hessian_projected_starts += workspace.projection_used ? 1 : 0;
        result.rism_hessian_max_residual =
            std::max(result.rism_hessian_max_residual, perturbed.residual);
        return std::move(perturbed.gradient);
      };
      const auto gp = gradient(plus, Point::Plus, result.rism_hessian_plus_iterations);
      const auto gm = gradient(minus, Point::Minus, result.rism_hessian_minus_iterations);
      position = original;
      for (std::size_t row = 0; row < degrees; ++row) {
        Vec3 difference = gp[row / 3] - gm[row / 3];
        result.hessian[row * degrees + column] =
            coordinate(difference, row % 3) / (2.0 * step);
      }
    }
    detail::symmetrize_hessian(result.hessian, degrees);
    detail::oz_collective_status(
        std::all_of(result.hessian.begin(), result.hessian.end(),
                    [](double value) { return std::isfinite(value); }),
        distributed, "OZ Hessian overflow on a rank");
    result.hessian_source = HessianSource::CentralDifferenceReference;
  }

  result.rism_direct_correlation = std::move(correlations.c);
  result.rism_total_correlation = std::move(correlations.h);
  return result;
}
} // namespace

namespace {
bool oz_distributed(const SolvationRequest &request) {
  return request.parallel.backend == ParallelBackend::MPI ||
         (request.parallel.backend == ParallelBackend::Auto &&
          mpi_runtime_initialized());
}
std::unique_ptr<detail::OzCorrelationWorkspace>
make_oz_workspace(const SolvationRequest &request, [[maybe_unused]] bool fp32_history = true) {
  const bool distributed = oz_distributed(request);
  if (distributed && mpi_runtime_initialized() && !detail::oz_request_agreed)
    detail::agree_oz_request_before_validation(request);
  const bool reaction_preagreed = detail::reaction_queries_agreed;
  if (distributed && !reaction_preagreed)
    detail::agree_reaction_queries(request, true);
  validate_request(request);
  validate_parallel_backend(request.parallel);
  validate_rism_request(request);
  (void)rism_grid_domain(request);
  if (request.rism_equation != RismEquation::OrnsteinZernike)
    throw std::invalid_argument(
        "solve_rism3d_oz requires the OrnsteinZernike equation");
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const double volume = std::pow(request.grid_spacing, 3);
  if (!std::isfinite(volume) || volume <= 0.0 ||
      !std::isfinite(static_cast<double>(n) * request.grid_spacing))
    throw std::invalid_argument(
        "OZ grid cell volume or domain extent is not representable");
  std::unique_ptr<detail::OzCorrelationWorkspace> workspace;
  if (distributed) {
    detail::oz_collective_status(!needs_stencil_fields(request), true,
        "correlation-seeded OZ Hessians require a rank-local solve");
    workspace = detail::make_mpi_oz_workspace(request);
  }
  else if (use_kokkos(request.parallel)) {
#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
    if (!request.parallel.distributed_fft)
      throw std::invalid_argument("OZ Kokkos solver requires FFT enabled");
    workspace = std::make_unique<FftOzWorkspace>(request, fp32_history);
#else
    throw std::invalid_argument(
        "OZ Kokkos solver requires LIBSOLVENT_ENABLE_KOKKOS_FFT=ON");
#endif
  } else
    workspace = std::make_unique<SerialOzWorkspace>(request);
  return workspace;
}

void agree_stage_state(bool distributed,
                       const std::array<unsigned long long, 4> &dispatch,
                       unsigned operation,
                       const std::array<unsigned long long, 8> &state) {
  if (!distributed)
    return;
  if (!mpi_runtime_initialized())
    throw std::runtime_error("OZ stage program requires active MPI_Init");
  // Retain dispatch scalars in moved-from objects so they can join the common
  // first packet and reject their missing state before any backend collective.
  SolvationRequest request;
  request.model = static_cast<ModelKind>(dispatch[0]);
  request.parallel.backend = static_cast<ParallelBackend>(dispatch[1]);
  request.rism_equation = static_cast<RismEquation>(dispatch[2]);
  request.continuum_cavity = static_cast<ContinuumCavity>(dispatch[3]);
  detail::agree_solvation_operation(request, operation);
#ifdef LIBSOLVENT_HAS_MPI
  std::array<unsigned long long, 8> smallest{}, largest{};
  MPI_Allreduce(state.data(), smallest.data(), 8, MPI_UNSIGNED_LONG_LONG,
                MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(state.data(), largest.data(), 8, MPI_UNSIGNED_LONG_LONG,
                MPI_MAX, MPI_COMM_WORLD);
  if (smallest != largest)
    throw std::invalid_argument("MPI ranks disagree on OZ program, generation or stage state");
#else
  (void)state;
#endif
}
std::atomic<std::uint64_t> distributed_program_counter{0};
std::uint64_t next_program_id() {
  auto current = distributed_program_counter.load(std::memory_order_relaxed);
  while (current != std::numeric_limits<std::uint64_t>::max())
    if (distributed_program_counter.compare_exchange_weak(
            current, current + 1, std::memory_order_relaxed))
      return current + 1;
  return 0;
}
} // namespace

struct RismOzStageProgram::Impl {
  SolvationRequest request;
  std::unique_ptr<detail::OzCorrelationWorkspace> workspace;
  RismOzStageStatus status;
  SolvationResult result;
  std::uint64_t id{0};
  std::array<unsigned long long, 8> packet(RismOzStage requested) const {
    return {static_cast<unsigned long long>(requested),
            static_cast<unsigned long long>(status.next_stage), id,
            status.generation, status.iterations, status.response_applications,
            status.final_unmixed_evaluation ? 1ULL : 0ULL, 1ULL};
  }
};

RismOzStageProgram::RismOzStageProgram(const SolvationRequest &request)
    : distributed_(oz_distributed(request)),
      dispatch_{static_cast<unsigned long long>(request.model),
                static_cast<unsigned long long>(request.parallel.backend),
                static_cast<unsigned long long>(request.rism_equation),
                static_cast<unsigned long long>(request.continuum_cavity)} {
  if (distributed_ && mpi_runtime_initialized())
    detail::agree_solvation_operation(request, 4);
  detail::SolvationOperationScope operation_scope(distributed_);
  if (request.model != ModelKind::RISM3D)
    throw std::invalid_argument("OZ stage program requires model=RISM3D");
  bool copied = true;
  try {
    impl_ = std::make_unique<Impl>();
    impl_->request = request;
  } catch (...) {
    copied = false;
  }
  detail::oz_collective_status(copied, distributed_ && mpi_runtime_initialized(),
                               "OZ stage request snapshot allocation failed on a rank");
  impl_->workspace = make_oz_workspace(impl_->request);
  if (distributed_) {
    impl_->id = next_program_id();
    detail::oz_collective_status(impl_->id != 0, true,
                                 "OZ stage program identifier exhausted on a rank");
    agree_stage_state(true, dispatch_, 4, impl_->packet(RismOzStage::Potential));
  }
}
RismOzStageProgram::~RismOzStageProgram() = default;
RismOzStageProgram::RismOzStageProgram(RismOzStageProgram &&) noexcept = default;
RismOzStageProgram &RismOzStageProgram::operator=(RismOzStageProgram &&) noexcept = default;

RismOzStageStatus RismOzStageProgram::status() const {
  if (!impl_)
    throw std::logic_error("OZ stage program has been moved from");
  return impl_->status;
}
RismOzStageData RismOzStageProgram::stage_data() const {
  if (!impl_)
    throw std::logic_error("OZ stage program has been moved from");
  RismOzStageData data;
  if (impl_->status.next_stage == RismOzStage::Potential) {
    // Device workspaces allocate resident views during construction, but no
    // physical fields exist until Potential has executed. Return an explicit
    // empty snapshot instead of exposing uninitialized device memory.
    data.iterations = impl_->status.iterations;
    data.response_applications = impl_->status.response_applications;
    data.residual = impl_->status.residual;
    data.converged = impl_->status.converged;
    data.final_unmixed_evaluation = impl_->status.final_unmixed_evaluation;
    return data;
  }
  // Finalize transfers the workspace into the public result.  Preserve the
  // same host snapshot boundary after that transfer so task adapters can
  // still publish the final c/h/density values without exposing backend
  // pointers or depending on a moved-from workspace.
  if (impl_->status.next_stage == RismOzStage::Complete) {
    data.direct_correlation = impl_->result.rism_direct_correlation;
    data.total_correlation = impl_->result.rism_total_correlation;
    data.density = impl_->result.solvent_density;
  } else {
    data = impl_->workspace->snapshot();
  }
  data.iterations = impl_->status.iterations;
  data.response_applications = impl_->status.response_applications;
  data.residual = impl_->status.residual;
  data.converged = impl_->status.converged;
  data.final_unmixed_evaluation = impl_->status.final_unmixed_evaluation;
  return data;
}
RismOzResponsePath RismOzStageProgram::response_path() const {
  if (!impl_)
    throw std::logic_error("OZ stage program has been moved from");
  return impl_->workspace->response_path();
}
const SolvationResult &RismOzStageProgram::result() const {
  if (!impl_ || impl_->status.next_stage != RismOzStage::Complete)
    throw std::logic_error("OZ stage result is available only after Complete");
  return impl_->result;
}
void RismOzStageProgram::execute(RismOzStage stage) {
  agree_stage_state(distributed_, dispatch_, 6,
                    impl_ ? impl_->packet(stage)
                          : std::array<unsigned long long, 8>{});
  advance(stage);
}
void RismOzStageProgram::advance(RismOzStage stage) {
  if (!impl_)
    throw std::logic_error("OZ stage program has been moved from");
  auto &state = impl_->status;
  if (stage != state.next_stage || stage == RismOzStage::Complete ||
      stage == RismOzStage::Failed)
    throw std::invalid_argument("OZ stage must match status().next_stage");
  detail::SolvationOperationScope operation_scope(distributed_);
  detail::ReactionQueryAgreementScope reaction_scope(distributed_);
  const auto &request = impl_->request;
  auto &workspace = *impl_->workspace;
  try {
    switch (stage) {
    case RismOzStage::Potential:
      workspace.prepare(request);
      state.next_stage = RismOzStage::Response;
      break;
    case RismOzStage::Response:
      workspace.response(request);
      ++state.response_applications;
      state.next_stage = RismOzStage::Closure;
      break;
    case RismOzStage::Closure:
      workspace.closure(request);
      if (!state.final_unmixed_evaluation)
        ++state.iterations;
      workspace.iteration_count(state.iterations);
      state.residual = workspace.current().residual;
      state.converged = state.residual <= request.convergence_threshold;
      state.next_stage = state.converged || state.final_unmixed_evaluation
                             ? RismOzStage::Finalize : RismOzStage::Mixing;
      break;
    case RismOzStage::Mixing:
      workspace.mix(request);
      state.final_unmixed_evaluation = state.iterations == request.max_iterations;
      state.next_stage = RismOzStage::Response;
      break;
    case RismOzStage::Finalize: {
      auto correlations = workspace.finalize(request, true);
      impl_->result = evaluate_oz_request(request, workspace, true, &correlations);
      state.next_stage = RismOzStage::Complete;
      break;
    }
    default:
      throw std::invalid_argument("Invalid executable OZ stage");
    }
  } catch (...) {
    state.next_stage = RismOzStage::Failed;
    throw;
  }
}
const SolvationResult &RismOzStageProgram::run() {
  // Complete is a cached query but still joins the public stage packet, so
  // peers at a different state reject before entering a backend collective.
  if (impl_ && impl_->status.next_stage == RismOzStage::Complete) {
    agree_stage_state(distributed_, dispatch_, 9, impl_->packet(RismOzStage::Complete));
    return result();
  }
  agree_stage_state(
      distributed_, dispatch_, 10,
      impl_ ? impl_->packet(impl_->status.next_stage)
            : std::array<unsigned long long, 8>{});
  // The entry packet agrees on the entire starting control state. Closure
  // reductions then produce one global defect, so all ranks advance through
  // the same remaining stages without repeating public-operation packets.
  // advance() retains each backend's completion/status collectives and its
  // existing scopes for nested physical work and Hessian displacements.
  detail::SolvationOperationScope operation_scope(distributed_);
  do {
    advance(impl_ ? impl_->status.next_stage : RismOzStage::Failed);
  } while (impl_->status.next_stage != RismOzStage::Complete);
  return result();
}
void RismOzStageProgram::restart() {
  agree_stage_state(distributed_, dispatch_, 7,
                    impl_ ? impl_->packet(RismOzStage::Potential)
                          : std::array<unsigned long long, 8>{});
  if (!impl_ || impl_->status.next_stage != RismOzStage::Complete)
    throw std::logic_error("OZ stage restart requires Complete");
  if (impl_->status.generation == std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("OZ stage generation exhausted");
  const auto generation = impl_->status.generation + 1;
  impl_->status = {};
  impl_->status.generation = generation;
  impl_->result = {};
}

SolvationResult detail::continue_oz_charges(OzCorrelationWorkspace& w,
    const SolvationRequest& request,const std::vector<double>& seed) {
  auto fields=w.solve(request,true,&seed);
  return evaluate_oz_request(request,w,true,&fields);
}

std::vector<double> detail::oz_host_potential(const SolvationRequest& request, std::size_t cells) {
  return interaction_potential(request,0,cells);
}

std::unique_ptr<detail::OzCorrelationWorkspace> detail::prepare_oz_linear_response(
    const SolvationRequest &request, SolvationResult &base) {
  if (oz_distributed(request))
    throw std::invalid_argument("OZ linear response requires a rank-local backend");
  auto workspace = make_oz_workspace(request);
  base = evaluate_oz_request(request,*workspace,true);
  return workspace;
}

#ifdef LIBSOLVENT_HAS_KOKKOS_FFT
namespace {
void check_kh_energy_request(const SolvationRequest &q) {
  if (q.model != ModelKind::RISM3D || q.derivatives != DerivativeLevel::Energy ||
      q.parallel.backend != ParallelBackend::Kokkos ||
      q.rism_equation != RismEquation::OrnsteinZernike ||
      q.rism_closure != RismClosure::KH || !detail::has_radial_response(q.solvent) ||
      q.rism_long_range_treatment != RismLongRangeTreatment::Disabled ||
      q.rism_apply_xvv_k0_correction || !q.reaction_potential_points.empty())
    throw std::invalid_argument(
        "Expected Kokkos, radial unsplit KH energy without k0 or feedback");
}

OzTwoGridEstimate two_grid_energy(const SolvationRequest &q, std::size_t limit,
                                   bool periodic, const std::vector<std::size_t> &wca_sites = {},
                                   const std::vector<double> *coarse_phi = nullptr,
                                   const std::vector<double> *fine_phi = nullptr) {
  check_kh_energy_request(q);
  if (q.grid_points < 4 || q.grid_points > std::numeric_limits<std::size_t>::max()/2)
    throw std::invalid_argument("Invalid two-grid OZ size");
  auto fine = q;
  fine.grid_points *= 2;
  fine.grid_spacing /= 2;
  fine.rism_iteration.acceleration = RismAcceleration::LinearMixing;
  auto low = make_oz_workspace(q);
  auto high = make_oz_workspace(fine);
  auto &coarse_fft = dynamic_cast<FftOzWorkspace &>(*low);
  auto &fine_fft = dynamic_cast<FftOzWorkspace &>(*high);
  coarse_fft.set_wca_sites(wca_sites);
  fine_fft.set_wca_sites(wca_sites);
  if (periodic) {
    coarse_fft.enable_periodic_coulomb(q, coarse_phi != nullptr);
    fine_fft.enable_periodic_coulomb(fine, fine_phi != nullptr);
    if (coarse_phi) coarse_fft.set_external_potential(*coarse_phi);
    if (fine_phi) fine_fft.set_external_potential(*fine_phi);
  }
  low->iterate(q);
  if (!(low->current().residual <= q.convergence_threshold))
    throw std::runtime_error("Two-grid KH coarse solve failed to converge");
  return detail::two_grid::cycle(coarse_fft.level(), fine_fft.level(&fine), q, limit);
}
} // namespace

namespace {
void check_external_kh_request(const SolvationRequest &q) {
  check_kh_energy_request(q);
  if (!q.electrostatic_sources.empty() || !q.electron_density.empty() ||
      q.solvent.rism_inverse_debye_length != 0 || q.grid_points < 4)
    throw std::invalid_argument("External OZ field requires an unscreened grid without other sources");
}
} // namespace

SolvationResult oz_pair_fields(const SolvationRequest &q,
                               const std::vector<double> &potential,
                               const std::vector<std::size_t> &wca_sites) {
  check_external_kh_request(q);
  auto workspace = make_oz_workspace(q);
  auto &fft = dynamic_cast<FftOzWorkspace &>(*workspace);
  fft.set_wca_sites(wca_sites);
  fft.enable_periodic_coulomb(q, true);
  fft.set_external_potential(potential);
  return evaluate_oz_request(q, *workspace, true);
}

namespace {
OzFieldResult solve_external_field(const SolvationRequest &q,
                                   const std::vector<double> &potential,
                                   const OzFieldResult *previous, bool periodic,
                                   const std::vector<std::size_t> &wca_sites,
                                   bool differentiate_moment, bool pse2) {
  check_external_kh_request(q);
  auto workspace = make_oz_workspace(q);
  auto &fft = dynamic_cast<FftOzWorkspace &>(*workspace);
  fft.set_wca_sites(wca_sites);
  if (periodic) fft.enable_periodic_coulomb(q, true);
  if (pse2) fft.enable_pse2();
  return fft.solve_field(q, potential, previous, differentiate_moment);
}
} // namespace

OzFieldResult oz_pse2_field(const SolvationRequest &q,
                            const std::vector<double> &potential,
                            const OzFieldResult *previous, bool periodic,
                            const std::vector<std::size_t> &wca_sites,
                            bool differentiate_moment) {
  return solve_external_field(q, potential, previous, periodic, wca_sites,
                              differentiate_moment, true);
}

OzFieldResult oz_kh_field(const SolvationRequest &q,
                          const std::vector<double> &potential,
                          const OzFieldResult *previous, bool periodic,
                          const std::vector<std::size_t> &wca_sites,
                          bool differentiate_moment) {
  return solve_external_field(q, potential, previous, periodic, wca_sites,
                              differentiate_moment, false);
}

OzTwoGridEstimate oz_two_grid_energy(const SolvationRequest &q, std::size_t limit) {
  return two_grid_energy(q, limit, false);
}

OzTwoGridEstimate oz_field_two_grid_energy(
    const SolvationRequest &q, const std::vector<double> &coarse_phi,
    const std::vector<double> &fine_phi, std::size_t limit,
    const std::vector<std::size_t> &wca_sites) {
  check_external_kh_request(q);
  return two_grid_energy(q, limit, true, wca_sites, &coarse_phi, &fine_phi);
}

OzTwoGridEstimate oz_periodic_two_grid_energy(
    const SolvationRequest &q, std::size_t limit, const std::vector<std::size_t> &wca_sites) {
  return two_grid_energy(q, limit, true, wca_sites);
}

SolvationResult oz_wca_cavity(const SolvationRequest &q) {
  check_kh_energy_request(q);
  if (!q.electrostatic_sources.empty() || !q.electron_density.empty() ||
      q.solvent.rism_inverse_debye_length != 0 || q.grid_points < 4)
    throw std::invalid_argument("WCA cavity needs an unscreened grid without extra sources");
  auto workspace = make_oz_workspace(q);
  dynamic_cast<FftOzWorkspace &>(*workspace).enable_wca_cavity();
  return evaluate_oz_request(q, *workspace, true);
}

OzPeriodicWork oz_periodic_work(const SolvationRequest &q,
                                const std::vector<std::size_t> &wca_sites,
                                double shift, bool fp32_history) {
  check_kh_energy_request(q);
  const auto tail = oz_lj_tail(q, wca_sites);
  auto workspace = make_oz_workspace(q, fp32_history);
  auto &fft = dynamic_cast<FftOzWorkspace &>(*workspace);
  fft.set_wca_sites(wca_sites);
  fft.set_shift(shift);
  fft.enable_periodic_coulomb(q);
  return fft.periodic_work(q, tail);
}

namespace {
OzPackingCycle solve_cycle(const SolvationRequest &q,
                           const std::vector<std::size_t> &wca_sites,
                           double shift, bool fp32_history,
                           detail::OzResponseFields *out, bool cycle) {
  check_external_kh_request(q);
  const auto tail = oz_lj_tail(q, wca_sites);
  auto workspace = make_oz_workspace(q, fp32_history);
  auto &fft = dynamic_cast<FftOzWorkspace &>(*workspace);
  fft.set_wca_sites(wca_sites);
  fft.set_shift(shift);
  fft.enable_periodic_coulomb(q);
  if (!cycle) {
    const auto full = fft.periodic_work(q, tail, &out->charged);
    fft.copy_resolvent(out->resolvent);
    return {{}, {}, full};
  }
  // Only atom charges change. Reuse the radial spectrum, mixer storage,
  // FFT plans and device buffers, resetting iteration history on each solve.
  auto off = q;
  bool charged = false;
  for (auto &a : off.molecule.atoms) {
    charged |= a.charge != 0.;
    a.charge = 0.;
  }
  const auto &sites = q.solvent.rism_sites;
  const bool coupled = std::any_of(sites.begin(), sites.end(),
      [](const auto &s) { return s.charge != 0.; });
  const auto l = fft.periodic_work(off, tail, out ? &out->uncharged : nullptr);
  const auto full = charged && coupled
      ? fft.periodic_work(q, tail, out ? &out->charged : nullptr) : l;
  fft.enable_pse2();
  const auto p = fft.periodic_work(off, tail, out ? &out->packing : nullptr);
  if (out) fft.copy_resolvent(out->resolvent);
  return {l, p, full};
}
} // namespace

OzPackingCycle oz_packing_cycle(const SolvationRequest &q,
                                const std::vector<std::size_t> &wca_sites,
                                double shift, bool fp32_history) {
  return solve_cycle(q, wca_sites, shift, fp32_history, nullptr, true);
}

detail::OzResponseFields detail::oz_response_fields(
    const SolvationRequest &q, const AmberXvvData &bulk,
    const std::vector<std::size_t> &wca_sites, bool cycle, double shift,
    bool fp32_history) {
  const auto &r = q.solvent.rism_radial_susceptibility;
  const auto &b = bulk.susceptibility;
  const auto &sites = q.solvent.rism_sites;
  const auto same_site = [](const RismSite &a, const RismSite &b) {
    return a.charge == b.charge && a.bulk_density == b.bulk_density &&
           a.lj_sigma == b.lj_sigma && a.lj_epsilon == b.lj_epsilon;
  };
  if (q.solvent.temperature != bulk.temperature ||
      !std::equal(sites.begin(), sites.end(), bulk.sites.begin(), bulk.sites.end(), same_site) ||
      r.wave_number_spacing != b.wave_number_spacing || r.sample_count != b.sample_count ||
      r.values != b.values)
    throw std::invalid_argument("OZ derivatives require the same XVV in the request and bulk");
  OzResponseFields result;
  result.cycle = solve_cycle(q, wca_sites, shift, fp32_history, &result, cycle);
  return result;
}

SolvationResult oz_periodic_pse2(const SolvationRequest &q,
                                  const std::vector<std::size_t> &wca_sites,
                                  const std::vector<double> &seed) {
  check_kh_energy_request(q);
  auto workspace = make_oz_workspace(q);
  auto &fft = dynamic_cast<FftOzWorkspace &>(*workspace);
  fft.set_wca_sites(wca_sites);
  fft.enable_periodic_coulomb(q);
  fft.enable_pse2();
  if (!seed.empty()) {
    if (!std::all_of(seed.begin(), seed.end(), [](double x) { return std::isfinite(x); }))
      throw std::invalid_argument("PSE-2 requires a finite direct seed");
    return detail::continue_oz_charges(fft, q, seed);
  }
  return evaluate_oz_request(q, *workspace, true);
}

SolvationResult oz_periodic_kh(const SolvationRequest &q,
                                const std::vector<std::size_t> &wca_sites) {
  check_kh_energy_request(q);
  auto workspace = make_oz_workspace(q);
  auto &fft = dynamic_cast<FftOzWorkspace &>(*workspace);
  fft.set_wca_sites(wca_sites);
  fft.enable_periodic_coulomb(q);
  return evaluate_oz_request(q, *workspace, true);
}
#endif

SolvationResult solve_rism3d_oz(const SolvationRequest &request) {
  const bool distributed = oz_distributed(request);
  if (distributed && mpi_runtime_initialized())
    detail::agree_solvation_operation(request, 8);
  detail::SolvationOperationScope operation_scope(distributed);
  if (request.rism_equation != RismEquation::OrnsteinZernike)
    throw std::invalid_argument("solve_rism3d_oz requires the OrnsteinZernike equation");
  if (distributed && !detail::oz_request_agreed)
    return solve_rism3d_mpi(request);
  auto workspace = make_oz_workspace(request);
  detail::ReactionQueryAgreementScope reaction_agreement_scope(distributed);
  return evaluate_oz_request(request, *workspace, true);
}

} // namespace libsolvent
