#include "SolventKernals/OzPressure.hpp"
#include "rism_oz_tail.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace libsolvent {
namespace {
using Labels = std::vector<std::size_t>;

struct Center {
  Vec3 position;
  double weight;
  std::size_t fragment;
};

// Only the nonlinear molecular term needs local moments. Partition the
// site-summed direct field, never the electrostatic potential or the KH solve.
OzFragmentResult partition(const AmberXvvData &v, const SolvationRequest &q,
                           const std::vector<double> &c, double energy,
                           double cubic, const Labels &ids, const Labels &wca,
                           bool external) {
  (void)oz_pressure(v, energy, 0.);
  const auto &atoms = q.molecule.atoms;
  const auto &s = q.solvent;
  if (ids.empty() || ids.size() != atoms.size() ||
      *std::max_element(ids.begin(), ids.end()) >= ids.size())
    throw std::invalid_argument(
        "Need consecutive fragment IDs from zero, one per atom");
  if (!q.electrostatic_sources.empty() || !q.electron_density.empty() ||
      q.rism_closure != RismClosure::KH || q.rism_apply_xvv_k0_correction ||
      q.rism_long_range_treatment != RismLongRangeTreatment::Disabled ||
      s.rism_inverse_debye_length != 0. || s.temperature != v.temperature ||
      s.rism_compressibility != v.compressibility ||
      s.rism_sites.size() != v.sites.size())
    throw std::invalid_argument(
        "Expected matching unsplit neutral KH request and XVV");
  for (std::size_t j = 0; j < v.sites.size(); ++j) {
    const auto &a = s.rism_sites[j], &b = v.sites[j];
    if (a.bulk_density != b.bulk_density || a.charge != b.charge ||
        a.lj_sigma != b.lj_sigma || a.lj_epsilon != b.lj_epsilon)
      throw std::invalid_argument("Fragment request and XVV sites differ");
  }

  std::vector<double> atomic;
  const auto tail = detail::lj_tail(q, wca, &atomic);
  const auto n = q.grid_points;
  const auto cells = c.size() / v.sites.size();
  if (c.size() % v.sites.size() || cells % n || (cells / n) % n ||
      cells / n / n != n)
    throw std::invalid_argument(
        "Need a complete direct field on the requested grid");
  const auto count = 1 + *std::max_element(ids.begin(), ids.end());
  std::vector<double> weights(count), charge(count), abs_charge(count),
      moments(count);
  std::vector<Center> centers;
  const double kt = 8.617333262145e-5 * v.temperature;
  for (std::size_t a = 0; a < atoms.size(); ++a) {
    const auto &atom = atoms[a];
    const auto f = ids[a];
    charge[f] += atom.charge;
    abs_charge[f] += std::abs(atom.charge);
    moments[f] -= atomic[a] / kt;
    // Use the parent LJ scale even for WCA contacts: this is a geometric
    // weight, not a dispersion energy added back into the Hamiltonian.
    double scale = 0.;
    for (const auto &site : v.sites)
      scale += site.bulk_density *
               std::sqrt(atom.rism_lj_epsilon * site.lj_epsilon) *
               std::pow(.5 * (atom.rism_lj_sigma + site.lj_sigma), 6);
    if (scale > 0.) {
      weights[f] += scale;
      centers.push_back({atom.position - q.rism_grid_center, scale, f});
    }
  }
  for (std::size_t f = 0; f < count; ++f) {
    if (!(weights[f] > 0. && std::isfinite(weights[f])))
      throw std::invalid_argument(
          "Each fragment needs at least one LJ contact");
    if (!external && std::abs(charge[f]) > 1.e-8 * std::max(1., abs_charge[f]))
      throw std::invalid_argument("Each fragment must be neutral");
  }

  const double dx = q.grid_spacing, dv = dx * dx * dx;
  const double floor2 = q.rism_minimum_distance * q.rism_minimum_distance;
  std::vector<double> axis(n);
  for (std::size_t i = 0; i < n; ++i)
    axis[i] = (i - .5 * (n - 1)) * dx;
  for (std::size_t k = 0; k < cells; ++k) {
    double m = 0.;
    for (std::size_t j = 0; j < v.sites.size(); ++j)
      m += v.sites[j].bulk_density * c[j * cells + k];
    if (count == 1) {
      moments[0] += dv * m;
      continue;
    }
    std::fill(weights.begin(), weights.end(), 0.);
    double sum = 0.;
    for (const auto &a : centers) {
      const auto x = axis[k % n] - a.position.x;
      const auto y = axis[k / n % n] - a.position.y;
      const auto z = axis[k / n / n] - a.position.z;
      const double r2 = std::max(floor2, x * x + y * y + z * z);
      const double w = a.weight / (r2 * r2 * r2);
      weights[a.fragment] += w;
      sum += w;
    }
    for (std::size_t f = 0; f < count; ++f)
      moments[f] += dv * m * (weights[f] / sum);
  }
  const double raw = energy + tail.energy;
  const double total = std::accumulate(moments.begin(), moments.end(), 0.);
  const double global = oz_collective_insertion(v, raw, total, cubic);
  double local = global;
  if (count > 1) {
    local = oz_collective_insertion(v, raw, 0., cubic);
    for (double m : moments)
      local += oz_collective_insertion(v, 0., m, 0.);
    if (!std::isfinite(local))
      throw std::overflow_error("Fragment pressure correction overflow");
  }
  return {local, global, raw, cubic, std::move(moments)};
}
} // namespace

OzFragmentResult oz_fragment_insertion(const AmberXvvData &v,
                                       const SolvationRequest &q,
                                       const SolvationResult &r,
                                       const Labels &ids, const Labels &wca) {
  if (!r.converged ||
      !(r.residual >= 0. && r.residual <= q.convergence_threshold) ||
      r.distributed || r.grid_z_begin || r.grid_z_extent != q.grid_points ||
      r.global_grid_points != q.grid_points ||
      r.density_site_count != v.sites.size() ||
      r.grid_center.x != q.rism_grid_center.x ||
      r.grid_center.y != q.rism_grid_center.y ||
      r.grid_center.z != q.rism_grid_center.z ||
      r.rism_total_correlation.size() != r.rism_direct_correlation.size())
    throw std::invalid_argument("Expected matching converged full KH result");
  return partition(v, q, r.rism_direct_correlation, r.energy,
                   oz_cubic_volume(v, r, q.grid_spacing), ids, wca, false);
}

OzFragmentResult oz_field_fragment_insertion(const AmberXvvData &v,
                                             const SolvationRequest &q,
                                             const OzFieldResult &r,
                                             const Labels &ids,
                                             const Labels &wca) {
  const auto n = q.grid_points;
  if (!(r.residual >= 0. && r.residual <= q.convergence_threshold) || n < 8 ||
      r.charge.size() / n / n != n + 18 || r.charge.size() % n ||
      (r.charge.size() / n) % n)
    throw std::invalid_argument("Expected a converged periodic KH field");
  return partition(v, q, r.direct, r.energy, r.cubic_volume, ids, wca, true);
}
} // namespace libsolvent
