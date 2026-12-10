#include "sasa_internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace libsolvent {
namespace {
using Real = long double;
constexpr Real pi = std::numbers::pi_v<Real>;
constexpr Real two_pi = 2 * pi;
constexpr Real four_pi = 4 * pi;

struct V3 {
  Real x{}, y{}, z{};
  V3 operator+(const V3& v) const { return {x+v.x,y+v.y,z+v.z}; }
  V3 operator-(const V3& v) const { return {x-v.x,y-v.y,z-v.z}; }
  V3 operator*(Real t) const { return {x*t,y*t,z*t}; }
  V3& operator+=(const V3& v) { x+=v.x; y+=v.y; z+=v.z; return *this; }
};
Real product(const V3& a, const V3& b) {
  return a.x*b.x+a.y*b.y+a.z*b.z;
}
V3 cross(const V3& a, const V3& b) {
  return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
Real length(const V3& a) { return std::hypot(a.x,a.y,a.z); }
V3 vector(const Vec3& a) { return {a.x,a.y,a.z}; }
double represented(Real value, const char* message) {
  const double result = static_cast<double>(value);
  if (!std::isfinite(value) || !std::isfinite(result))
    throw std::overflow_error(message);
  return result;
}

struct Cap {
  std::size_t neighbour{};
  V3 e, u, v; // e,u,v form the circle frame: u x v = e.
  Real c{}, s{}, distance{}, dc_dd{};
};
struct Arc { Real first{}, last{}; };

void append_interval(std::vector<Arc>& intervals, Real centre, Real width) {
  if (centre < 0) centre += two_pi;
  const Real first = centre-width;
  const Real last = centre+width;
  if (first < 0) {
    intervals.push_back({first+two_pi,two_pi});
    intervals.push_back({0,last});
  } else if (last > two_pi) {
    intervals.push_back({first,two_pi});
    intervals.push_back({0,last-two_pi});
  } else {
    intervals.push_back({first,last});
  }
}

// The j circle is n(theta)=c_j e_j+s_j(u_j cos(theta)+v_j sin(theta)).
// Cap k hides it where A cos(theta)+B sin(theta)>C. Union these intervals
// and retain their complement. Endpoints have zero area and need no special
// ownership; this handles arbitrary overlapping caps and disconnected SAS.
std::vector<Arc> exposed_arcs(const std::vector<Cap>& caps,
                              std::size_t selected) {
  const auto& cap = caps[selected];
  std::vector<Arc> intervals;
  intervals.reserve(2*caps.size());
  for (std::size_t k = 0; k < caps.size(); ++k) {
    if (k == selected) continue;
    const auto& other = caps[k];
    const Real a = cap.s*product(cap.u,other.e);
    const Real b = cap.s*product(cap.v,other.e);
    const Real threshold = other.c-cap.c*product(cap.e,other.e);
    const Real amplitude = std::hypot(a,b);
    if (amplitude == 0) {
      if (threshold < 0) return {};
      continue;
    }
    if (threshold <= -amplitude) return {};
    if (threshold >= amplitude) continue;
    append_interval(intervals,std::atan2(b,a),
                    std::acos(std::clamp(threshold/amplitude,Real(-1),Real(1))));
  }
  std::sort(intervals.begin(),intervals.end(),[](const Arc& a, const Arc& b) {
    return a.first < b.first;
  });
  std::vector<Arc> exposed;
  Real end = 0;
  for (const auto& interval : intervals) {
    if (interval.first > end) exposed.push_back({end,interval.first});
    end = std::max(end,interval.last);
  }
  if (end < two_pi) exposed.push_back({end,two_pi});
  return exposed;
}

// Integrate the sphere-area one-form omega=(p x n).dn/(1+p.n).
// Its only singularity is n=-p, chosen strictly inside a buried cap. Stokes
// therefore gives the exposed solid angle by summing -integral(omega) over
// the increasing-theta arcs (increasing theta puts the buried cap on the
// left). No contour stitching or modulo-4*pi area correction is necessary.
// On a circle, omega=[(p.e+c)/(a+b cos(theta)+t sin(theta))-c]dtheta.
// a^2-b^2-t^2=(p.e+c)^2. The reciprocal denominator has an atan2 primitive;
// computing its positive phase difference directly avoids tan branch cuts.
Real exposed_solid_angle(const Cap& cap, const Arc& arc, const V3& p) {
  const Real span = arc.last-arc.first;
  const Real projection = product(p,cap.e);
  const Real discriminant = projection+cap.c;
  if (discriminant == 0) return cap.c*span;
  const Real b = cap.s*product(p,cap.u);
  const Real t = cap.s*product(p,cap.v);
  const Real a = 1+cap.c*projection;
  const Real rho = std::hypot(b,t);
  const Real scale = a+rho;
  if (scale <= 0)
    throw std::runtime_error("SAS boundary gauge is numerically singular");
  const Real phase = std::atan2(t,b);
  const Real first_half = (arc.first-phase)/2;
  const Real last_half = (arc.last-phase)/2;
  // Divide both primitive coordinates by scale, avoiding tiny*huge products.
  const Real ratio = std::abs(discriminant)/scale;
  const Real denominator = std::cos(first_half)*std::cos(last_half)+
      ratio*ratio*std::sin(first_half)*std::sin(last_half);
  const Real numerator = ratio*std::sin(span/2);
  const Real phase_difference = span == two_pi
      ? pi : std::atan2(std::max(Real(0),numerator),denominator);
  return cap.c*span-std::copysign(2*phase_difference,discriminant);
}

bool same_boundary(const Cap& first, const Cap& second) {
  // This tolerance only recognizes machine-indistinguishable boundaries;
  // it is not a physical smoothing width. Their separate force assignment
  // has no unique limit, so the public differentiability flag is cleared.
  constexpr Real tolerance = 64*std::numeric_limits<Real>::epsilon();
  return length(first.e-second.e) <= tolerance &&
         std::abs(first.c-second.c) <= tolerance;
}
bool complementary_boundary(const Cap& first, const Cap& second) {
  constexpr Real tolerance = 64*std::numeric_limits<Real>::epsilon();
  return length(first.e+second.e) <= tolerance &&
         std::abs(first.c+second.c) <= tolerance;
}

void validate_sasa_arguments(const Molecule& molecule,
                             const std::vector<double>& atomic_radii,
                             double probe_radius,
                             const std::vector<double>& coefficients) {
  const std::size_t count = molecule.atoms.size();
  if (atomic_radii.size() != count ||
      (!coefficients.empty() && coefficients.size() != count))
    throw std::invalid_argument("SAS radii and coefficients must match atom count");
  if (!std::isfinite(probe_radius) || probe_radius < 0)
    throw std::invalid_argument("SAS probe radius must be finite and nonnegative");
}
} // namespace

namespace detail {

struct PreparedSasa::Data {
  std::vector<Real> radii, weights;
  std::vector<V3> positions;
  std::vector<std::size_t> order;
  Real largest_radius{0};

  using OrderIterator = std::vector<std::size_t>::const_iterator;
  std::pair<OrderIterator, OrderIterator> neighbour_window(std::size_t atom) const {
    const Real width = radii[atom]+largest_radius;
    const auto first = std::lower_bound(order.begin(),order.end(),
        positions[atom].x-width,[&](std::size_t j, Real x) { return positions[j].x < x; });
    const auto last = std::upper_bound(first,order.end(),
        positions[atom].x+width,[&](Real x, std::size_t j) { return x < positions[j].x; });
    return {first,last};
  }
};

PreparedSasa::PreparedSasa(
    const Molecule& molecule, const std::vector<double>& atomic_radii,
    double probe_radius, const std::vector<double>& coefficients) {
  validate_sasa_arguments(molecule, atomic_radii, probe_radius, coefficients);
  const std::size_t count = molecule.atoms.size();
  auto data = std::make_shared<Data>();
  data->radii.resize(count);
  data->weights.resize(count);
  data->positions.resize(count);
  data->order.resize(count);
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(atomic_radii[i]) || atomic_radii[i] <= 0)
      throw std::invalid_argument("SAS atomic radius must be positive and finite");
    if (!coefficients.empty() && !std::isfinite(coefficients[i]))
      throw std::invalid_argument("SAS coefficients must be finite");
    const auto& position = molecule.atoms[i].position;
    if (!std::isfinite(position.x) || !std::isfinite(position.y) ||
        !std::isfinite(position.z))
      throw std::invalid_argument("SAS requires finite atom coordinates");
    data->positions[i] = vector(position);
    data->radii[i] = Real(atomic_radii[i])+Real(probe_radius);
    data->weights[i] = coefficients.empty() ? Real(1) : Real(coefficients[i]);
    const double full_area = represented(four_pi*data->radii[i]*data->radii[i],
                                        "SAS sphere area is not representable");
    if (full_area <= 0)
      throw std::overflow_error("SAS sphere area underflows");
    data->largest_radius = std::max(data->largest_radius,data->radii[i]);
  }
  // Conservative x-axis neighbour pruning, followed by exact 3D overlap.
  // No dense N*N distance/area matrix is retained.
  std::iota(data->order.begin(),data->order.end(),std::size_t(0));
  std::sort(data->order.begin(),data->order.end(),[&](std::size_t a, std::size_t b) {
    return data->positions[a].x < data->positions[b].x;
  });
  data_ = std::move(data);
}

SphereUnionAreas PreparedSasa::evaluate(std::size_t atom_begin,
                                        std::size_t atom_end,
                                        bool with_gradient) const {
  const auto& radii = data_->radii;
  const auto& positions = data_->positions;
  const auto& weights = data_->weights;
  const std::size_t count = radii.size();
  if (atom_begin > count || atom_end < atom_begin)
    throw std::invalid_argument("SAS atom ownership range is invalid");
  atom_end = std::min(atom_end,count);
  SphereUnionAreas result;
  result.areas.resize(count);
  std::vector<V3> gradient;
  if (with_gradient) {
    result.gradient.resize(count);
    gradient.resize(count);
  }
  Real weighted_area = 0;
  for (std::size_t i = atom_begin; i < atom_end; ++i) {
    const Real radius = radii[i];
    const Real weight = weights[i];
    const auto [first,last] = data_->neighbour_window(i);
    bool buried = false;
    std::vector<Cap> caps;
    for (auto entry = first; entry != last; ++entry) {
      const std::size_t j = *entry;
      if (i == j) continue;
      const Real other_radius = radii[j];
      const V3 displacement = positions[j]-positions[i];
      const Real sum = radius+other_radius;
      if (std::abs(displacement.y) > sum || std::abs(displacement.z) > sum)
        continue;
      const Real distance = length(displacement);
      const Real distance_tolerance = 16*std::numeric_limits<Real>::epsilon()*
                                      std::max(distance,sum);
      if (std::abs(distance-sum) <= distance_tolerance)
        result.differentiable = false;
      if (distance > sum) continue;
      if (distance == sum) { result.differentiable = false; continue; }
      if (distance == 0 && radius == other_radius) {
        result.differentiable = false;
        if (j < i) { buried = true; break; }
        continue;
      }
      const Real difference = std::abs(radius-other_radius);
      if (std::abs(distance-difference) <= distance_tolerance)
        result.differentiable = false;
      if (distance <= other_radius-radius) { buried = true; break; }
      if (distance <= radius-other_radius) continue;
      Cap cap;
      cap.neighbour = j;
      cap.distance = distance;
      // Componentwise division does not overflow the reciprocal for a tiny
      // but representable centre separation.
      cap.e = {displacement.x/distance,displacement.y/distance,
               displacement.z/distance};
      // Choose the least parallel coordinate axis for a well-conditioned frame.
      const Real ax = std::abs(cap.e.x), ay = std::abs(cap.e.y), az = std::abs(cap.e.z);
      const V3 axis = ax <= ay && ax <= az ? V3{1,0,0}
          : ay <= az ? V3{0,1,0} : V3{0,0,1};
      cap.u = cross(axis,cap.e);
      cap.u = cap.u*(1/length(cap.u));
      cap.v = cross(cap.e,cap.u);
      cap.c = (distance/radius+
          ((radius-other_radius)/distance)*((radius+other_radius)/radius))/2;
      // A rounded tangency can put c just outside its mathematically allowed
      // range. Preserve the limiting area, flag the unresolved derivative,
      // and avoid evaluating a singular zero-radius boundary circle.
      if (cap.c >= 1 && std::abs(distance-sum) <= distance_tolerance) {
        result.differentiable = false;
        continue;
      }
      if (cap.c <= -1 && distance <= difference+distance_tolerance) {
        result.differentiable = false;
        buried = true;
        break;
      }
      if (!std::isfinite(cap.c) || cap.c <= -1 || cap.c >= 1)
        throw std::overflow_error("SAS intersecting cap cannot be resolved numerically");
      cap.s = std::sqrt((1-cap.c)*(1+cap.c));
      if (with_gradient)
        cap.dc_dd = (1+((other_radius-radius)/distance)*
                           ((other_radius+radius)/distance))/(2*radius);
      bool duplicate = false;
      for (const auto& previous : caps) {
        if (complementary_boundary(cap,previous))
          result.differentiable = false;
        if (same_boundary(cap,previous)) {
          result.differentiable = false;
          duplicate = true;
          break;
        }
      }
      if (!duplicate) caps.push_back(cap);
    }
    if (buried) continue;
    if (caps.empty()) {
      const Real area = four_pi*radius*radius;
      result.areas[i] = represented(area,"SAS area is not representable");
      weighted_area += weight*area;
      continue;
    }
    const auto largest_cap = std::min_element(caps.begin(),caps.end(),
        [](const Cap& a, const Cap& b) { return a.c < b.c; });
    const V3 gauge = largest_cap->e*Real(-1);
    Real solid_angle = 0;
    for (std::size_t selected = 0; selected < caps.size(); ++selected) {
      const auto& cap = caps[selected];
      const auto arcs = exposed_arcs(caps,selected);
      for (const auto& arc : arcs) {
        solid_angle += exposed_solid_angle(cap,arc,gauge);
        if (with_gradient) {
          const Real span = arc.last-arc.first;
          // Shape derivative of the exposed-domain indicator. Endpoint motion
          // cancels between adjoining arcs, so no atan2/acos differentiation is
          // needed. This is Eq. (9) of Klenin et al., JCC 32 (2011) 2647-2653,
          // DOI:10.1002/jcc.21844, expressed in the circle's local frame.
          // The integral around a complete circle is exactly zero. Enforcing
          // that identity avoids amplifying sin(2*pi) roundoff by 1/d for
          // nearly coincident balls. The half-angle form also avoids subtracting
          // nearly equal sine/cosine endpoint values on short arcs.
          const Real middle = (arc.first+arc.last)/2;
          const V3 tangent_integral = span == two_pi ? V3{} :
              (cap.u*std::cos(middle)+cap.v*std::sin(middle))*
                  (2*std::sin(span/2));
          const V3 contribution = (cap.e*(span*cap.dc_dd)-
              tangent_integral*(cap.s/cap.distance))*(weight*radius*radius);
          gradient[cap.neighbour] += contribution;
          gradient[i] += contribution*Real(-1);
        }
      }
    }
    // Only remove floating-point summation overshoot, never wrap a failed
    // boundary integral into the allowed range (which can hide topology bugs).
    const Real tolerance = Real(512)*std::numeric_limits<Real>::epsilon()*
                           (1+caps.size())*four_pi;
    if (!std::isfinite(solid_angle) || solid_angle < -tolerance ||
        solid_angle > four_pi+tolerance)
      throw std::runtime_error("SAS boundary integral is outside sphere area bounds");
    solid_angle = std::clamp(solid_angle,Real(0),four_pi);
    const Real area = radius*radius*solid_angle;
    result.areas[i] = represented(area,"SAS area is not representable");
    weighted_area += weight*area;
  }
  if (with_gradient)
    for (std::size_t i = 0; i < count; ++i) {
      result.gradient[i] = {
          represented(gradient[i].x,"SAS Cartesian gradient is not representable"),
          represented(gradient[i].y,"SAS Cartesian gradient is not representable"),
          represented(gradient[i].z,"SAS Cartesian gradient is not representable")};
    }
  result.weighted_area = represented(weighted_area,"weighted SAS area is not representable");
  return result;
}

std::vector<double> PreparedSasa::owner_work_estimates(std::size_t atom_begin,
                                                     std::size_t atom_end) const {
  const std::size_t count = data_->radii.size();
  if (atom_begin > count || atom_end < atom_begin)
    throw std::invalid_argument("SAS atom ownership range is invalid");
  atom_end = std::min(atom_end,count);
  std::vector<double> estimates(atom_end-atom_begin);
  for (std::size_t i = atom_begin; i < atom_end; ++i) {
    const auto [first,last] = data_->neighbour_window(i);
    // The positive-radius window always includes its own finite centre.
    // Convert before squaring so the integer candidate count cannot overflow.
    const Real candidates = Real(last-first)-Real(1);
    const double estimate = represented(Real(1)+Real(count)+candidates*candidates,
                                       "SAS owner work estimate is not representable");
    if (estimate <= 0)
      throw std::overflow_error("SAS owner work estimate must be positive");
    estimates[i-atom_begin] = estimate;
  }
  return estimates;
}
} // namespace detail

SphereUnionAreas weighted_sasa(
    const Molecule& molecule, const std::vector<double>& atomic_radii,
    double probe_radius, const std::vector<double>& coefficients,
    std::size_t atom_begin, std::size_t atom_end) {
  // Retain the public validation order before preparing the shared geometry.
  validate_sasa_arguments(molecule, atomic_radii, probe_radius, coefficients);
  if (atom_begin > molecule.atoms.size() || atom_end < atom_begin)
    throw std::invalid_argument("SAS atom ownership range is invalid");
  const detail::PreparedSasa prepared(molecule, atomic_radii, probe_radius, coefficients);
  return prepared.evaluate(atom_begin, atom_end);
}
} // namespace libsolvent
