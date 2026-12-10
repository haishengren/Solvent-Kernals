#include "charge_space_modes.hpp"
#include "rism_oz_internal.hpp"
#include "rism_radial_response.hpp"
#include <Kokkos_Core.hpp>
#include <SolventKernals/KhChargingPath.hpp>
#include <libsolvent/validation.hpp>
#include <map>
#include <numeric>

namespace SolventKernals::research {
namespace {
using namespace libsolvent;
using Field = std::vector<double>;
constexpr double kB = 8.617333262145e-5;
double fraction(double t) {
  if (!(t >= 0 && t <= 1))
    throw std::invalid_argument("KH charging fraction outside [0,1]");
  return t;
}
// f = P_KH(1+h) - h²/2. The zero-density boundary is part of its domain.
double f(double g) {
  if (g >= 1)
    return 0;
  if (g == 0)
    return .5;
  const double h = g - 1;
  if (std::abs(h) < .001)
    return h * h * h * (-1. / 6 + h * (1. / 12 + h * (-1. / 20 + h / 30)));
  return g * std::log(g) - h - .5 * h * h;
}
// Invert p = log(g) - g + 1 on the depleted branch. Work in log(g);
// expm1 retains the square-root approach to p=0.
double conjugate_h(double p) {
  if (p == 0)
    return 0;
  if (p < -38)
    return -1;
  double x = p < -1 ? p - 1 : -std::sqrt(-2 * p);
  for (int i = 0; i < 12; ++i) {
    const double h = std::expm1(x);
    const double r =
        std::abs(x) < 1e-3
            ? -x * x * (.5 + x * (1. / 6 + x * (1. / 24 + x / 120))) - p
            : x - h - p;
    const double dx = r / h;
    x += dx;
    if (std::abs(dx) <= 4e-16 * (1 + std::abs(x)))
      break;
  }
  return std::expm1(x);
}
// Positive definiteness on the represented band, via convex interpolation of
// radial matrices. Fail closed on an unresolved zero mode or nonreciprocity.
void check_spectrum(const SolvationRequest &q, std::size_t n) {
  const auto &tab = q.solvent.rism_radial_susceptibility;
  const auto &sites = q.solvent.rism_sites;
  const auto S = sites.size();
  const double last = detail::radial_sample_coordinate(
      n, q.grid_spacing, tab.wave_number_spacing, n / 2, n / 2, n / 2);
  if (!std::isfinite(last) || tab.sample_count < 2 ||
      last > double(tab.sample_count - 1))
    throw std::invalid_argument(
        "radial susceptibility does not cover the charging grid");
  for (std::size_t k = 0; k <= std::size_t(std::ceil(last)); ++k) {
    Field m(S * S);
    double mag = 0.;
    for (std::size_t i = 0; i < S; ++i)
      for (std::size_t j = 0; j < S; ++j) {
        const double v =
            tab.values[(i * S + j) * tab.sample_count + k] *
            std::sqrt(sites[i].bulk_density / sites[j].bulk_density);
        m[i * S + j] = v;
        mag = std::max(mag, std::abs(v));
      }
    const double tol = 64 * std::numeric_limits<double>::epsilon() * S * mag;
    for (std::size_t i = 0; i < S; ++i)
      for (std::size_t j = 0; j < i; ++j) {
        if (std::abs(m[i * S + j] - m[j * S + i]) > tol)
          throw std::invalid_argument(
              "charging path needs density-weighted reciprocal susceptibility");
        m[i * S + j] = m[j * S + i] = .5 * (m[i * S + j] + m[j * S + i]);
      }
    if (!(detail::charge_space::symmetric_modes(m, S).floor > tol))
      throw std::invalid_argument(
          "positive radial susceptibility could not be established");
  }
}
Field response(detail::OzCorrelationWorkspace &w, Field &x, bool device) {
  Field h(x.size());
  if (!device) {
    w.apply_chi(x.data(), h.data());
    return h;
  }
  Kokkos::View<double *> in("kh_charging_in", x.size()),
      out("kh_charging_out", x.size());
  auto host = Kokkos::create_mirror_view(in);
  std::copy(x.begin(), x.end(), host.data());
  Kokkos::deep_copy(in, host);
  w.apply_chi(in.data(), out.data());
  Kokkos::deep_copy(host, out);
  std::copy_n(host.data(), x.size(), h.begin());
  return h;
}
struct Anchor {
  // c and h=chi*c are scaled together to enforce primal feasibility.
  Field c, h, p, y, hy, g;
  double residual{};
};
} // namespace
struct KhChargingPath::Impl {
  libsolvent::SolvationRequest base;
  Field dq, b0, db, weight;
  std::map<double, Anchor> anchors;
  std::unique_ptr<detail::OzCorrelationWorkspace> workspace;
  double kT{};
  std::size_t cells{};
  Impl(const SolvationRequest &q, const Field &increment)
      : base(q), dq(increment) {
    if (q.model != ModelKind::RISM3D ||
        q.rism_equation != RismEquation::OrnsteinZernike ||
        q.rism_closure != RismClosure::KH || q.rism_apply_xvv_k0_correction ||
        q.rism_long_range_treatment != RismLongRangeTreatment::Disabled ||
        !q.electron_density.empty() || !q.electrostatic_sources.empty() ||
        q.solvent.rism_radial_susceptibility.values.empty())
      throw std::invalid_argument(
          "KH path requires unsplit radial OZ and atom-charge sources");
    if (dq.empty() || dq.size() != q.molecule.atoms.size())
      throw std::invalid_argument("one increment per solute atom required");
    long double total = 0, abs_total = 0;
    for (double d : dq) {
      if (!std::isfinite(d))
        throw std::invalid_argument("nonfinite charge increment");
      total += d;
      abs_total += std::abs(d);
    }
    if (std::abs(total) >
        32 * std::numeric_limits<double>::epsilon() * abs_total)
      throw std::invalid_argument("charging path must conserve total charge");
    base.derivatives = DerivativeLevel::Energy;
    base.reaction_potential_points.clear();
    validate_request(base);
    validate_rism_request(base);
    const auto n = rism_grid_domain(base).points;
    check_spectrum(base, n);
    cells = n * n * n;
    kT = kB * q.solvent.temperature;
    const double dv = std::pow(q.grid_spacing, 3);
    for (const auto &s : q.solvent.rism_sites)
      weight.push_back(kT * dv * s.bulk_density);
    auto delta = base;
    for (std::size_t i = 0; i < dq.size(); ++i) {
      delta.molecule.atoms[i].charge = dq[i];
      delta.molecule.atoms[i].rism_lj_epsilon = 0;
    }
    b0 = detail::oz_host_potential(base, cells);
    db = detail::oz_host_potential(delta, cells);
    for (auto &v : b0)
      v /= -kT;
    for (auto &v : db)
      v /= -kT;
    add(0);
    add(1);
  }
  void add(double t) {
    fraction(t);
    if (anchors.contains(t))
      return;
    auto q = base;
    for (std::size_t j = 0; j < dq.size(); ++j)
      q.molecule.atoms[j].charge += t * dq[j];
    SolvationResult state;
    if (!workspace)
      workspace = detail::prepare_oz_linear_response(q, state);
    else {
      auto near = anchors.lower_bound(t);
      if (near == anchors.end() ||
          (near != anchors.begin() &&
           t - std::prev(near)->first < near->first - t))
        --near;
      state = detail::continue_oz_charges(*workspace, q, near->second.c);
    }
    Anchor a;
    a.residual = state.residual;
    a.c = std::move(state.rism_direct_correlation);
    a.h = std::move(state.rism_total_correlation);
    a.g = std::move(state.solvent_density);
    a.y.resize(a.c.size());
    a.p.resize(a.c.size());
    for (std::size_t i = 0; i < a.c.size(); ++i) {
      const double b = std::fma(t, db[i], b0[i]);
      // Keep the complementary field accurate even inside a hard repulsive
      // core.
      a.y[i] = std::max(b, a.c[i]);
      a.p[i] = std::min(0., b - a.c[i]);
      a.g[i] /= q.solvent.rism_sites[i / cells].bulk_density;
    }
    a.hy =
        response(*workspace, a.y,
                 workspace->response_path() == RismOzResponsePath::BatchedFFT);
    const double low = *std::min_element(a.h.begin(), a.h.end());
    if (low <= -1) {
      const double scale =
          (1. - 8 * std::numeric_limits<double>::epsilon()) / (-low);
      for (auto &x : a.h)
        x *= scale;
      for (auto &x : a.c)
        x *= scale;
    }
    anchors.emplace(t, std::move(a));
  }
};

KhChargingPath::KhChargingPath(const SolvationRequest &q, const Field &d)
    : impl_(std::make_unique<Impl>(q, d)) {}
KhChargingPath::~KhChargingPath() = default;
KhChargingPath::KhChargingPath(KhChargingPath &&) noexcept = default;
KhChargingPath &KhChargingPath::operator=(KhChargingPath &&) noexcept = default;
void KhChargingPath::add_anchor(double t) { impl_->add(t); }
std::size_t KhChargingPath::anchor_count() const {
  return impl_->anchors.size();
}
ChargingWindow KhChargingPath::window(double t) const {
  fraction(t);
  const auto &v = *impl_;
  auto right = v.anchors.lower_bound(t), left = right;
  if (right->first != t)
    --left;
  const double s =
      left == right ? 0 : (t - left->first) / (right->first - left->first);
  const auto &a = left->second, &b = right->second;
  long double lower = 0, upper = 0, absolute = 0;
  for (std::size_t i = 0; i < a.h.size(); ++i) {
    const double h = std::lerp(a.h[i], b.h[i], s), g = 1 + h,
                 c = std::lerp(a.c[i], b.c[i], s);
    const double p = std::lerp(a.p[i], b.p[i], s),
                 y = std::lerp(a.y[i], b.y[i], s);
    const double hy = std::lerp(a.hy[i], b.hy[i], s), hp = conjugate_h(p);
    const double ext = std::fma(t, v.db[i], v.b0[i]), w = v.weight[i / v.cells];
    lower += w * (-y + .5 * hp * hp - .5 * y * hy);
    upper += w * (f(g) - ext * g + .5 * c * h);
    absolute += w * (std::abs(y) + .5 * hp * hp + .5 * std::abs(y * hy) +
                     std::abs(f(g)) + std::abs(ext * g) + .5 * std::abs(c * h));
  }
  const double pad =
      128 * std::numeric_limits<double>::epsilon() * (1 + absolute);
  ChargingWindow result{double(lower) - pad, double(upper) + pad};
  if (!std::isfinite(result.lower_eV) || !std::isfinite(result.upper_eV) ||
      result.upper_eV < result.lower_eV)
    throw std::runtime_error("numerically inconsistent KH charging interval");
  return result;
}
// Difference of the two local Bregman divergences. In two depleted
// cells it is (a+b)*2*(atanh(x)-x), x=(a-b)/(a+b).
static double local_asymmetry(double a, double b, double pa, double pb) {
  if (a == b || (a >= 1 && b >= 1))
    return 0;
  const double d = a - b;
  if (a <= 1 && b <= 1) {
    const double x = d / (a + b);
    if (std::abs(x) < .025) {
      const double t = x * x;
      return 2 * (a + b) * x * t *
             (1. / 3 + t * (1. / 5 + t * (1. / 7 + t * (1. / 9 + t / 11))));
    }
    // Use the unrounded closure exponent if the density underflowed.
    const double la = a > 0 ? std::log(a) : pa - 1,
                 lb = b > 0 ? std::log(b) : pb - 1;
    return (a + b) * (la - lb) - 2 * d;
  }
  auto derivative = [](double g, double fallback) {
    if (g >= 1)
      return 0.;
    if (g == 0)
      return fallback;
    const double h = g - 1;
    if (std::abs(h) < .001)
      return h * h * (-.5 + h * (1. / 3 + h * (-.25 + h / 5)));
    return std::log(g) - h;
  };
  return 2 * (f(a) - f(b)) - d * (derivative(a, pa) + derivative(b, pb));
}
ChargingRelaxation KhChargingPath::relaxation() const {
  const auto &v = *impl_;
  const auto &a = v.anchors.at(0), &b = v.anchors.at(1);
  ChargingRelaxation out{0, 0, Field(v.weight.size())};
  if (std::all_of(v.db.begin(), v.db.end(), [](double x) { return x == 0; }))
    return out;
  long double sum = 0;
  double contrast = 0, scale = 1;
  std::vector<long double> pieces(v.weight.size(), 0);
  for (std::size_t i = 0; i < a.g.size(); ++i) {
    const double diff = b.g[i] - a.g[i], w = v.weight[i / v.cells];
    contrast = std::max(contrast, std::abs(diff));
    scale = std::max({scale, a.g[i], b.g[i]});
    // Exact symmetric work: <g_A-g_B,u_B-u_A>. No subtraction
    // of large total free energies to recover a second-order signal.
    sum += w * diff * v.db[i];
    pieces[i / v.cells] += w * local_asymmetry(a.g[i], b.g[i], a.p[i], b.p[i]);
  }
  if (contrast <= 8 * (a.residual + b.residual +
                       std::numeric_limits<double>::epsilon() * scale))
    throw std::runtime_error("charge-induced density change is unresolved at "
                             "the endpoint residuals");
  const long double asym = std::accumulate(pieces.begin(), pieces.end(), 0.L);
  out.forward_eV = double(.5L * (sum + asym));
  out.reverse_eV = double(.5L * (sum - asym));
  if (!(out.forward_eV >= 0 && out.reverse_eV >= 0) ||
      !std::isfinite(out.forward_eV) || !std::isfinite(out.reverse_eV))
    throw std::runtime_error(
        "frozen relaxation work is unresolved; tighten endpoint convergence");
  std::copy(pieces.begin(), pieces.end(), out.asymmetry_by_site_eV.begin());
  return out;
}
} // namespace SolventKernals::research
