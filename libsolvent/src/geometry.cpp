#include "libsolvent/geometry.hpp"
#include "smd_radii.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace libsolvent {
Vec3 operator+(Vec3 a, const Vec3& b) { return a += b; }
Vec3 operator-(Vec3 a, const Vec3& b) { return a -= b; }
Vec3 operator*(Vec3 a, double s) { a.x *= s; a.y *= s; a.z *= s; return a; }
double dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
double Molecule::total_charge() const { double q = 0.0; for (const auto& atom : atoms) q += atom.charge; return q; }

namespace {
std::vector<SurfacePoint> sphere_union_surface(const Molecule& molecule,
    std::size_t points_per_atom, const std::vector<double>& atomic_radii, double probe_radius) {
  std::vector<SurfacePoint> surface;
  if (points_per_atom == 0) return surface;
  constexpr double pi = 3.1415926535897932384626433832795;
  const double golden_angle = pi * (3.0 - std::sqrt(5.0));
  std::vector<double> expanded_radii(atomic_radii.size());
  for (std::size_t i = 0; i < atomic_radii.size(); ++i) {
    expanded_radii[i] = atomic_radii[i]+probe_radius;
    if (!std::isfinite(expanded_radii[i]) || expanded_radii[i] <= 0.0)
      throw std::invalid_argument("expanded atomic cavity radius must be positive and finite");
  }
  for (std::size_t atom_index = 0; atom_index < molecule.atoms.size(); ++atom_index) {
    const auto& atom = molecule.atoms[atom_index];
    if (!std::isfinite(atom.position.x) || !std::isfinite(atom.position.y) ||
        !std::isfinite(atom.position.z))
      throw std::invalid_argument("atomic surface requires finite atom coordinates");
    const double radius = expanded_radii[atom_index];
    const double area = 4.0 * pi * radius * radius / static_cast<double>(points_per_atom);
    if (!std::isfinite(area) || area <= 0.0)
      throw std::overflow_error("atomic surface area is not representable");
    for (std::size_t i = 0; i < points_per_atom; ++i) {
      const double y = 1.0 - (2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(points_per_atom));
      const double r = std::sqrt(std::max(0.0, 1.0 - y*y));
      const double theta = golden_angle * static_cast<double>(i);
      Vec3 normal{r * std::cos(theta), y, r * std::sin(theta)};
      const Vec3 position = atom.position + normal * radius;
      const double represented_radius = norm(position - atom.position);
      if (!std::isfinite(position.x) || !std::isfinite(position.y) ||
          !std::isfinite(position.z) || !std::isfinite(represented_radius) ||
          represented_radius <= 0.0)
        throw std::overflow_error("atomic surface position is not representable");
      // The union of probe-expanded atomic spheres retains exposed patches
      // (a solvent-accessible surface, without re-entrant SES patches).
      // Dropping tesserae hidden inside a neighbouring expanded
      // sphere avoids counting buried atomic area twice and is shared by PCM,
      // COSMO, and the SMD CDS surface.
      bool exposed = true;
      for (std::size_t other_index = 0; other_index < molecule.atoms.size(); ++other_index) {
        if (other_index == atom_index) continue;
        const auto& other = molecule.atoms[other_index];
        const double other_radius = expanded_radii[other_index];
        if (norm(position - other.position) < other_radius) {
          exposed = false;
          break;
        }
      }
      if (exposed) surface.push_back({position, normal, area, atom_index});
    }
  }
  return surface;
}

std::vector<SurfacePoint> density_surface(const SolvationRequest& request,
    const std::vector<double>& atomic_radii, double probe_radius) {
  auto surface = sphere_union_surface(request.molecule,request.surface_points_per_atom,
                                      atomic_radii,probe_radius);
  if ((!request.use_density_cavity && !request.use_density_isosurface) ||
      request.electron_density.empty()) return surface;

  const double width = std::max(request.cavity_density_width, 1.0e-8);
  const double threshold = std::max(request.cavity_density_threshold, 0.0);
  // The density grid spacing is independent of the logistic transition width.
  // A probe-scale Gaussian gives a stable local interpolation for sparse
  // quadrature points while `width` controls only the cavity transition.
  const double kernel_width = std::max(0.5, probe_radius);
  const double inverse_variance = 0.5 / (kernel_width * kernel_width);
  constexpr double pi = 3.1415926535897932384626433832795;
  const double gaussian_normalization =
      1.0 / std::pow(2.0 * pi * kernel_width * kernel_width, 1.5);

  const auto interpolated_density = [&](const Vec3& position) {
    double weighted_density = 0.0;
    double total_weight = 0.0;
    for (const auto& point : request.electron_density) {
      const Vec3 displacement = position - point.position;
      const double exponent = std::max(-60.0,
                                       -dot(displacement, displacement) * inverse_variance);
      const double weight = std::max(point.weight, 0.0) * std::exp(exponent);
      weighted_density += weight * std::max(point.density, 0.0) *
                          (request.use_density_isosurface ? gaussian_normalization : 1.0);
      total_weight += weight;
    }
    if (request.use_density_isosurface) {
      return weighted_density;
    }
    return total_weight > 0.0 ? weighted_density / total_weight : 0.0;
  };

  if (request.use_density_isosurface) {
    const std::size_t sample_count =
        std::max<std::size_t>(request.density_isosurface_samples, 8);
    for (auto& tessera : surface) {
      if (tessera.atom_index >= request.molecule.atoms.size()) continue;
      const auto& atom = request.molecule.atoms[tessera.atom_index];
      const double reference_radius =
          std::max(norm(tessera.position - atom.position), 1.0e-8);
      // Keep the reconstructed surface outside the selected atomic radius;
      // sparse density quadratures can otherwise create an unphysical tiny
      // cavity around a single interpolation point.
      const double inner_radius = std::max(atomic_radii[tessera.atom_index], 0.5 * reference_radius);
      const double outer_radius = reference_radius + 4.0 * kernel_width;
      double previous_radius = inner_radius;
      double previous_density =
          interpolated_density(atom.position + tessera.normal * previous_radius);
      bool found_crossing = false;
      for (std::size_t sample = 1; sample <= sample_count; ++sample) {
        const double fraction = static_cast<double>(sample) /
                                static_cast<double>(sample_count);
        const double radius = inner_radius +
                              fraction * (outer_radius - inner_radius);
        const double density =
            interpolated_density(atom.position + tessera.normal * radius);
        if (previous_density >= threshold && density < threshold) {
          double lower = previous_radius;
          double upper = radius;
          for (int iteration = 0; iteration < 18; ++iteration) {
            const double midpoint = 0.5 * (lower + upper);
            const double midpoint_density = interpolated_density(
                atom.position + tessera.normal * midpoint);
            if (midpoint_density >= threshold) lower = midpoint;
            else upper = midpoint;
          }
          const double isodensity_radius = 0.5 * (lower + upper);
          tessera.position = atom.position + tessera.normal * isodensity_radius;
          tessera.area *= (isodensity_radius * isodensity_radius) /
                          (reference_radius * reference_radius);
          found_crossing = true;
          break;
        }
        previous_radius = radius;
        previous_density = density;
      }
      (void)found_crossing;
    }
    return surface;
  }

  for (auto& tessera : surface) {
    const double density = interpolated_density(tessera.position);
    const double logistic_argument = std::clamp((density - threshold) / width, -60.0, 60.0);
    tessera.area *= 1.0 / (1.0 + std::exp(logistic_argument));
  }
  return surface;
}
bool intrinsic_smd(const SolvationRequest& request) {
  return request.solvent.smd_parameterized && request.smd_radii_mode == SmdRadiiMode::Intrinsic;
}

std::vector<double> provided_radii(const Molecule& molecule) {
  std::vector<double> radii;
  radii.reserve(molecule.atoms.size());
  for (const auto& atom : molecule.atoms) radii.push_back(atom.radius);
  return radii;
}
} // namespace

double smd_vdw_radius(int atomic_number) {
  if (atomic_number < 1 || atomic_number > 118)
    throw std::invalid_argument("SMD atomic radius requires atomic_number in [1, 118]");
  if (atomic_number > static_cast<int>(detail::smd_cds_vdw_radii.size())) return 2.0;
  return detail::smd_cds_vdw_radii[static_cast<std::size_t>(atomic_number-1)];
}

double smd_intrinsic_coulomb_radius(int atomic_number, double hbond_acidity) {
  if (atomic_number < 1 || atomic_number > 118)
    throw std::invalid_argument("SMD atomic radius requires atomic_number in [1, 118]");
  if (!std::isfinite(hbond_acidity) || hbond_acidity < 0.0)
    throw std::invalid_argument("SMD intrinsic oxygen radius requires finite nonnegative acidity");
  if (atomic_number == 8) return 1.52+1.80*std::max(0.0,0.43-hbond_acidity);
  if (atomic_number > static_cast<int>(detail::smd_coulomb_radii.size())) return 2.0;
  return detail::smd_coulomb_radii[static_cast<std::size_t>(atomic_number-1)];
}

std::vector<SurfacePoint> fibonacci_surface(const Molecule& molecule,
    std::size_t points_per_atom, double probe_radius) {
  if (points_per_atom == 0) return {};
  return sphere_union_surface(molecule,points_per_atom,provided_radii(molecule),probe_radius);
}

std::vector<SurfacePoint> density_cavity_surface(const SolvationRequest& request) {
  if (request.model != ModelKind::SMD || !intrinsic_smd(request))
    return density_surface(request,provided_radii(request.molecule),request.solvent.probe_radius);
  std::vector<double> radii;
  radii.reserve(request.molecule.atoms.size());
  for (const auto& atom : request.molecule.atoms)
    radii.push_back(smd_intrinsic_coulomb_radius(atom.atomic_number,request.solvent.smd_hbond_acidity));
  // The intrinsic Coulomb radius itself defines the dielectric boundary.
  return density_surface(request,radii,0.0);
}

std::vector<SurfacePoint> smd_cds_surface(const SolvationRequest& request) {
  if (!intrinsic_smd(request))
    return density_surface(request,provided_radii(request.molecule),request.solvent.smd_probe_radius);
  std::vector<double> radii;
  radii.reserve(request.molecule.atoms.size());
  for (const auto& atom : request.molecule.atoms)
    radii.push_back(smd_vdw_radius(atom.atomic_number));
  return density_surface(request,radii,request.solvent.smd_probe_radius);
}
} // namespace libsolvent
