#include "rism_oz_tail.hpp"
#include "libsolvent/validation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace libsolvent {
namespace {
// J_p(z) = integral from 0 to z of (a^2+t^2)^(-p) dt.
using Moments = std::array<double, 6>;
Moments edge(double a2, double z) {
  Moments j{};
  const double a = std::sqrt(a2);
  j[1] = std::atan(z / a) / a;
  double inv = 1;
  for (int p = 2; p <= 5; ++p) {
    inv /= a2 + z * z;
    j[p] = (z * inv + (2 * p - 3) * j[p - 1]) / (2 * (p - 1) * a2);
  }
  return j;
}

struct Exterior {
  double r6 = 0, r12 = 0;
};
// The divergence theorem converts each exterior integral into six face
// integrals, then twelve edges. All coordinates are relative to one atom.
Exterior exterior(Vec3 u, double half, double floor) {
  const double dist[3][2] = {{half + u.x, half - u.x},
                             {half + u.y, half - u.y},
                             {half + u.z, half - u.z}};
  for (const auto &axis : dist)
    for (double d : axis)
      if (d <= floor)
        throw std::invalid_argument(
            "OZ LJ tail needs all LJ cores inside the box");
  Exterior sum;
  for (int axis = 0; axis < 3; ++axis) {
    for (double d : dist[axis]) {
      Moments boundary{};
      for (double y : dist[(axis + 1) % 3])
        for (double z : dist[(axis + 2) % 3]) {
          const auto a = edge(d * d + y * y, z), b = edge(d * d + z * z, y);
          for (int p = 1; p <= 5; ++p)
            boundary[p] += y * a[p] + z * b[p];
        }
      double face = 0;
      for (int p = 2; p <= 6; ++p) {
        face = (boundary[p - 1] + 2 * (p - 2) * face) / (2 * (p - 1) * d * d);
        if (p == 3)
          sum.r6 += d * face / 3;
        if (p == 6)
          sum.r12 += d * face / 9;
      }
    }
  }
  return sum;
}
} // namespace

OzTailCorrection detail::lj_tail(const SolvationRequest &q,
                                 const std::vector<std::size_t> &wca_sites,
                                 std::vector<double> *atomic) {
  if (q.model != ModelKind::RISM3D ||
      q.rism_equation != RismEquation::OrnsteinZernike ||
      q.derivatives != DerivativeLevel::Energy ||
      q.solvent.rism_sites.empty() || q.grid_points < 4)
    throw std::invalid_argument(
        "LJ tail requires an OZ energy request with explicit solvent sites");
  validate_request(q);
  for (auto index : wca_sites)
    if (index >= q.solvent.rism_sites.size())
      throw std::invalid_argument("WCA site index out of range");
  const double half = .5 * q.grid_points * q.grid_spacing;
  double energy = 0;
  if (atomic) atomic->assign(q.molecule.atoms.size(), 0.);
  for (std::size_t j = 0; j < q.molecule.atoms.size(); ++j) {
    const auto &atom = q.molecule.atoms[j];
    if (!atom.rism_lj_epsilon)
      continue;
    const auto integral = exterior(atom.position - q.rism_grid_center, half,
                                   q.rism_minimum_distance);
    for (std::size_t i = 0; i < q.solvent.rism_sites.size(); ++i) {
      const auto &site = q.solvent.rism_sites[i];
      if (!site.lj_epsilon)
        continue;
      if (std::find(wca_sites.begin(), wca_sites.end(), i) != wca_sites.end()) {
        const auto r = atom.position - q.rism_grid_center;
        const double margin = half - std::max({std::abs(r.x), std::abs(r.y), std::abs(r.z)});
        if (margin < std::exp2(1.0/6) * 0.5 * (atom.rism_lj_sigma + site.lj_sigma))
          throw std::invalid_argument("WCA pair extends beyond the cube; increase padding");
        continue;
      }
      const double eps =
          std::sqrt(atom.rism_lj_epsilon) * std::sqrt(site.lj_epsilon);
      const double sigma6 =
          std::pow(.5 * (atom.rism_lj_sigma + site.lj_sigma), 6);
      const double term = 4 * site.bulk_density * eps * sigma6 *
                          (sigma6 * integral.r12 - integral.r6);
      energy += term;
      if (atomic) (*atomic)[j] += term;
    }
  }
  const double moment = -energy / (8.617333262145e-5 * q.solvent.temperature);
  if (!std::isfinite(energy) || !std::isfinite(moment))
    throw std::runtime_error("Nonfinite OZ LJ tail");
  return {energy, moment};
}

OzTailCorrection oz_lj_tail(const SolvationRequest &q,
                            const std::vector<std::size_t> &wca_sites) {
  return detail::lj_tail(q, wca_sites, nullptr);
}
} // namespace libsolvent
