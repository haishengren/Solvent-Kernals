#include "SolventKernals/SurfaceLayers.hpp"
#include "swig_pcm.hpp"
#include "swig_gaussian_kernel.hpp"
#include "libsolvent/geometry.hpp"
#include "libsolvent/validation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace libsolvent {
namespace {
constexpr double pi = 3.1415926535897932384626433832795;
constexpr std::size_t supported_points = 302;
// Gregersen--York JCP 122, 194110 (2005), Table II; also PySCF PCM XI[302].
constexpr double gaussian_width_302 = 4.90498088169;

bool finite(const Vec3& p) {
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

double magnitude(const Vec3& p) {
  return std::hypot(p.x, p.y, p.z);
}

double switch_h(double x) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  // The coefficient 6 is missing from the printed SWIG Eq. (3.19).
  if (x > 0.5) return 1.0-switch_h(1.0-x);
  return x*x*x*(10.0 + x*(-15.0 + 6.0*x));
}

void require_positive(double value, const char* message) {
  if (!std::isfinite(value) || value <= 0.0)
    throw std::invalid_argument(message);
}

struct AngularPoint { Vec3 normal; double weight; };

constexpr std::array<AngularPoint, supported_points> angular_rule{{
#include "data/lebedev_302.inc"
}};

} // namespace

double combined_gaussian_exponent(double first, double second) {
  require_positive(first, "Gaussian exponents must be positive and finite");
  require_positive(second, "Gaussian exponents must be positive and finite");
  return detail::swig_combined_exponent(first, second);
}

GaussianCoulombKernel gaussian_coulomb_kernel(double exponent, double distance) {
  require_positive(exponent, "Gaussian exponent must be positive and finite");
  if (!std::isfinite(distance) || distance < 0.0)
    throw std::invalid_argument("Gaussian distance must be nonnegative and finite");
  const auto result = detail::swig_gaussian_core(exponent, distance);
  if (!std::isfinite(result.potential) || !std::isfinite(result.radial_coefficient) ||
      !std::isfinite(result.radial_derivative_over_distance))
    throw std::overflow_error("Gaussian Coulomb kernel is not representable");
  return result;
}

SwigSurface swig_cavity_surface(const SolvationRequest& request) {
  if (request.model == ModelKind::RISM3D || request.use_density_cavity ||
      request.use_density_isosurface)
    throw std::invalid_argument("SWIG requires a fixed continuum atomic-sphere cavity");
  if (request.swig.lebedev_points != supported_points)
    throw std::invalid_argument("SWIG supports only the calibrated 302-point Lebedev rule");
  const auto& atoms = request.molecule.atoms;
  const auto& rule = angular_rule;
  SwigSurface surface;
  surface.atom_count = atoms.size();
  if (atoms.size() > surface.points.max_size()/rule.size())
    throw std::length_error("SWIG surface exceeds the host vector size range");
  surface.points.reserve(atoms.size()*rule.size());
  std::vector<double> radius(atoms.size()), inner(atoms.size()), width(atoms.size());
  const bool intrinsic = request.model == ModelKind::SMD && request.solvent.smd_parameterized &&
                         request.smd_radii_mode == SmdRadiiMode::Intrinsic;
  const double t = std::sqrt(static_cast<double>(supported_points)/14.0);
  // Rationalized equivalent of .5+t-sqrt(t*t-1/28), avoiding cancellation.
  const double alpha = 0.5 + (1.0/28.0)/(t+std::sqrt(t*t-1.0/28.0));
  for (std::size_t a = 0; a < atoms.size(); ++a) {
    if (!finite(atoms[a].position))
      throw std::invalid_argument("SWIG atom coordinates must be finite");
    radius[a] = intrinsic
        ? smd_intrinsic_coulomb_radius(atoms[a].atomic_number, request.solvent.smd_hbond_acidity)
        : atoms[a].radius + request.solvent.probe_radius;
    require_positive(radius[a], "SWIG cavity radii must be positive and finite");
    width[a] = radius[a]/t;
    inner[a] = radius[a] - alpha*width[a];
    require_positive(width[a], "SWIG switching width is not representable");
    require_positive(inner[a], "SWIG inner switching radius is not representable");
  }
  std::vector<double> factors(atoms.size()), prefix(atoms.size()+1), suffix(atoms.size()+1);
  for (std::size_t owner = 0; owner < atoms.size(); ++owner) {
    for (const auto& angular : rule) {
      const Vec3 position = atoms[owner].position + angular.normal*radius[owner];
      const double area = angular.weight*radius[owner]*radius[owner];
      const double exponent = gaussian_width_302/(radius[owner]*std::sqrt(angular.weight));
      if (!finite(position) || magnitude(position-atoms[owner].position) <= 0.0)
        throw std::overflow_error("SWIG surface position is not representable");
      require_positive(area, "SWIG base area is not representable");
      require_positive(exponent, "SWIG Gaussian exponent is not representable");
      for (std::size_t other = 0; other < atoms.size(); ++other) {
        if (other == owner) { factors[other] = 1.0; continue; }
        const double distance = magnitude(position-atoms[other].position);
        if (!std::isfinite(distance))
          throw std::overflow_error("SWIG switching distance is not representable");
        factors[other] = switch_h((distance-inner[other])/width[other]);
      }
      prefix[0] = suffix[atoms.size()] = 1.0;
      for (std::size_t a = 0; a < atoms.size(); ++a) prefix[a+1] = prefix[a]*factors[a];
      for (std::size_t a = atoms.size(); a-- > 0;) suffix[a] = suffix[a+1]*factors[a];
      const std::size_t index = surface.points.size();
      surface.points.push_back({position, angular.normal, owner, radius[owner],
                                area, prefix.back(), exponent});
      for (std::size_t other = 0; other < atoms.size(); ++other) {
        if (other == owner || factors[other] == 0.0 || factors[other] == 1.0) continue;
        const Vec3 displacement = position-atoms[other].position;
        const double distance = magnitude(displacement);
        const double x = (distance-inner[other])/width[other];
        const double coefficient = prefix[other]*suffix[other+1] *
            30.0*x*x*(1.0-x)*(1.0-x)/(width[other]*distance);
        const Vec3 derivative = displacement*coefficient;
        if (!finite(derivative))
          throw std::overflow_error("SWIG exposure derivative is not representable");
        if (coefficient != 0.0)
          surface.exposure_derivatives.push_back({index, other, derivative});
      }
    }
  }
  return surface;
}

std::vector<Vec3> contract_swig_exposure_gradient(
    const SwigSurface& surface, const std::vector<double>& coefficients) {
  if (coefficients.size() != surface.points.size())
    throw std::invalid_argument("SWIG exposure coefficients must match the surface size");
  for (double value : coefficients)
    if (!std::isfinite(value))
      throw std::invalid_argument("SWIG exposure coefficients must be finite");
  std::vector<Vec3> result(surface.atom_count);
  for (const auto& term : surface.exposure_derivatives) {
    if (term.point_index >= surface.points.size() || term.other_atom >= surface.atom_count ||
        surface.points[term.point_index].atom_index >= surface.atom_count || !finite(term.derivative))
      throw std::invalid_argument("invalid SWIG exposure derivative metadata");
    const Vec3 value = term.derivative*coefficients[term.point_index];
    result[surface.points[term.point_index].atom_index] += value;
    result[term.other_atom] -= value;
  }
  for (const auto& value : result)
    if (!finite(value)) throw std::overflow_error("SWIG exposure gradient is not representable");
  return result;
}

namespace detail {
namespace {
constexpr double coulomb_prefactor = 14.3996454784255;

class DenseLU {
  std::size_t n_;
  std::vector<double> original_, lu_;
  std::vector<std::size_t> permutation_;
public:
  DenseLU(std::vector<double> matrix, std::size_t n)
      : n_(n), original_(std::move(matrix)), lu_(original_), permutation_(n) {
    std::iota(permutation_.begin(), permutation_.end(), 0);
    for (double value : lu_)
      if (!std::isfinite(value)) throw std::runtime_error("SWIG matrix contains a non-finite entry");
    for (std::size_t column = 0; column < n_; ++column) {
      std::size_t pivot = column;
      for (std::size_t row = column+1; row < n_; ++row)
        if (std::abs(lu_[row*n_+column]) > std::abs(lu_[pivot*n_+column])) pivot = row;
      if (lu_[pivot*n_+column] == 0.0)
        throw std::runtime_error("SWIG boundary matrix is singular");
      if (pivot != column) {
        for (std::size_t j = 0; j < n_; ++j) std::swap(lu_[column*n_+j], lu_[pivot*n_+j]);
        std::swap(permutation_[column], permutation_[pivot]);
      }
      for (std::size_t row = column+1; row < n_; ++row) {
        const double factor = (lu_[row*n_+column] /= lu_[column*n_+column]);
        for (std::size_t j = column+1; j < n_; ++j)
          lu_[row*n_+j] -= factor*lu_[column*n_+j];
      }
    }
  }
  std::vector<double> solve(const std::vector<double>& rhs, bool transpose = false) const {
    if (rhs.size() != n_) throw std::invalid_argument("SWIG linear-system dimensions do not match");
    std::vector<double> work(n_), result(n_);
    if (!transpose) {
      for (std::size_t i = 0; i < n_; ++i) {
        work[i] = rhs[permutation_[i]];
        for (std::size_t j = 0; j < i; ++j) work[i] -= lu_[i*n_+j]*work[j];
      }
      for (std::size_t i = n_; i-- > 0;) {
        for (std::size_t j = i+1; j < n_; ++j) work[i] -= lu_[i*n_+j]*work[j];
        work[i] /= lu_[i*n_+i];
      }
      result = std::move(work);
    } else {
      for (std::size_t i = 0; i < n_; ++i) {
        work[i] = rhs[i];
        for (std::size_t j = 0; j < i; ++j) work[i] -= lu_[j*n_+i]*work[j];
        work[i] /= lu_[i*n_+i];
      }
      for (std::size_t i = n_; i-- > 0;)
        for (std::size_t j = i+1; j < n_; ++j) work[i] -= lu_[j*n_+i]*work[j];
      for (std::size_t i = 0; i < n_; ++i) result[permutation_[i]] = work[i];
    }
    long double residual2 = 0.0L, rhs2 = 0.0L;
    for (std::size_t i = 0; i < n_; ++i) {
      if (!std::isfinite(result[i])) throw std::runtime_error("SWIG solve produced a non-finite value");
      long double residual = -static_cast<long double>(rhs[i]);
      for (std::size_t j = 0; j < n_; ++j)
        residual += static_cast<long double>(original_[transpose ? j*n_+i : i*n_+j])*result[j];
      residual2 += residual*residual;
      rhs2 += static_cast<long double>(rhs[i])*rhs[i];
    }
    if (!std::isfinite(residual2) ||
        std::sqrt(residual2) > 1.0e-8L*std::max(std::sqrt(rhs2), 1.0e-14L))
      throw std::runtime_error("SWIG boundary solve failed its relative residual check");
    return result;
  }
};
} // namespace

SolvationResult solve_swig_continuum_electrostatics(
    const SolvationRequest& request, bool with_gradient) {
  validate_request(request);
  if (request.continuum_cavity != ContinuumCavity::SWIG)
    throw std::invalid_argument("SWIG electrostatics requires continuum_cavity=SWIG");
  SolvationResult result;
  result.reaction_potential.resize(request.reaction_potential_points.size());
  if (with_gradient) result.gradient.resize(request.molecule.atoms.size());
  const double epsilon = std::max(request.solvent.dielectric, 1.0);
  if (epsilon == 1.0) return result;
  const auto surface = swig_cavity_surface(request);
  const auto& points = surface.points;
  const std::size_t n = points.size();
  if (n != 0 && n > std::vector<double>{}.max_size()/n)
    throw std::length_error("SWIG dense matrix exceeds the host vector size range");
  const bool conductor = request.model == ModelKind::COSMO;
  const double f = (1.0-1.0/epsilon)/(1.0+1.0/epsilon);
  const double scale = conductor
      ? (1.0-1.0/epsilon)/(1.0+request.solvent.cosmo_dielectric_offset/epsilon) : 1.0;
  std::vector<ChargeSource> sources;
  sources.reserve(electrostatic_source_count(request));
  for_each_electrostatic_source(request, [&](const Vec3& position, double charge) {
    sources.push_back({position, charge});
  });
  // Explicit ESP sources are fixed inputs. Otherwise the atom/nuclear prefix
  // moves with its corresponding atom; density quadrature points stay fixed.
  const std::size_t moving_sources = request.electrostatic_sources.empty()
      ? request.molecule.atoms.size() : 0;
  std::vector<double> single(n*n), dielectric(conductor ? 0 : n*n), potential(n), rhs(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& p = points[i];
    for (const auto& source : sources)
      potential[i] += source.charge*gaussian_coulomb_kernel(
          p.gaussian_exponent, magnitude(p.position-source.position)).potential;
    if (!std::isfinite(potential[i])) throw std::overflow_error("SWIG source potential overflow");
  }
  for (std::size_t i = 0; i < n; ++i) {
    double bv = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      double d = 0.0;
      if (i == j) {
        const double self = points[i].gaussian_exponent*std::sqrt(2.0/pi);
        single[i*n+j] = self; // S'=S*F, so its self term has no division by F
        d = -self/(2.0*points[i].radius);
      } else {
        const Vec3 displacement = points[i].position-points[j].position;
        const auto kernel = gaussian_coulomb_kernel(combined_gaussian_exponent(
            points[i].gaussian_exponent, points[j].gaussian_exponent), magnitude(displacement));
        single[i*n+j] = kernel.potential*points[j].exposure;
        d = kernel.radial_coefficient*dot(points[j].normal, displacement);
      }
      if (!conductor) {
        const double b = d*points[j].base_area*points[j].exposure/(2.0*pi);
        dielectric[i*n+j] = (i == j ? 1.0 : 0.0)-f*b;
        bv += b*potential[j];
      }
    }
    rhs[i] = conductor ? -potential[i] : -f*(potential[i]-bv);
  }
  DenseLU single_lu(std::move(single), n);
  std::vector<double> boundary_potential;
  std::unique_ptr<DenseLU> dielectric_lu;
  if (conductor) boundary_potential = std::move(rhs);
  else {
    dielectric_lu = std::make_unique<DenseLU>(std::move(dielectric), n);
    boundary_potential = dielectric_lu->solve(rhs);
  }
  const auto amplitudes = single_lu.solve(boundary_potential);
  std::vector<double> charges(n);
  long double energy = 0.0L;
  for (std::size_t i = 0; i < n; ++i) {
    charges[i] = points[i].exposure*amplitudes[i];
    energy += static_cast<long double>(potential[i])*charges[i];
  }
  result.energy = static_cast<double>(0.5L*coulomb_prefactor*scale*energy);
  if (!std::isfinite(result.energy)) throw std::overflow_error("SWIG electrostatic energy overflow");
  if (with_gradient || !request.reaction_potential_points.empty()) {
    std::vector<double> z(n), lambda, response(n);
    if (conductor) {
      // S is symmetric before the column scaling S'=S*F. Its transformed
      // adjoint still obeys z=-q, including exact zero-exposure columns.
      for (std::size_t i = 0; i < n; ++i) z[i] = -charges[i];
    } else {
      std::vector<double> fv(n);
      for (std::size_t i = 0; i < n; ++i) fv[i] = points[i].exposure*potential[i];
      z = single_lu.solve(fv, true);
      lambda = dielectric_lu->solve(z, true);
    }
    for (std::size_t i = 0; i < n; ++i) {
      // R=(1-f)*I-M; hence R^T*lambda=(1-f)*lambda-z.
      response[i] = conductor ? 2.0*charges[i]
          : charges[i]+(1.0-f)*lambda[i]-z[i];
      if (!std::isfinite(response[i]))
        throw std::overflow_error("SWIG potential response overflow");
    }
    for (std::size_t k = 0; k < result.reaction_potential.size(); ++k) {
      long double value = 0.0L;
      for (std::size_t i = 0; i < n; ++i) {
        value += static_cast<long double>(response[i])*gaussian_coulomb_kernel(
            points[i].gaussian_exponent,
            magnitude(request.reaction_potential_points[k]-points[i].position)).potential;
      }
      result.reaction_potential[k] = static_cast<double>(0.5L*coulomb_prefactor*scale*value);
      if (!std::isfinite(result.reaction_potential[k]))
        throw std::overflow_error("SWIG reaction potential overflow");
    }
    if (with_gradient) {
      std::vector<double> exposure_response(n), ell, w;
      if (!conductor) {
        ell.resize(n); w.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
          ell[i] = f*lambda[i]/(2.0*pi);
          w[i] = potential[i]+boundary_potential[i];
          exposure_response[i] = potential[i]*amplitudes[i];
        }
      } else {
        for (std::size_t i = 0; i < n; ++i) {
          const double self = points[i].gaussian_exponent*std::sqrt(2.0/pi);
          // The original conductor equation simplifies the full F response
          // to -ci*u_i^2, without a division by F or a cancelling dot product.
          exposure_response[i] = -self*amplitudes[i]*amplitudes[i];
        }
      }
      // Every ordered row contributes once. A future row-owner partition can
      // accumulate a partial exposure_response vector and contract all its
      // sparse dF entries locally before reducing the atom gradients.
      for (std::size_t i = 0; i < n; ++i) {
        const std::size_t owner_i = points[i].atom_index;
        for (std::size_t j = 0; j < n; ++j) {
          if (i == j) {
            if (!conductor) {
              // Curvature self Dii=-ci/(2Ri) is fixed under translation, but
              // dBii=Dii*A0_i*dF_i remains part of the exposure response.
              const double self = points[i].gaussian_exponent*std::sqrt(2.0/pi);
              exposure_response[i] += ell[i]*w[i]*points[i].base_area *
                                       (-self/(2.0*points[i].radius));
            }
            continue;
          }
          const Vec3 displacement = points[i].position-points[j].position;
          const auto kernel = gaussian_coulomb_kernel(combined_gaussian_exponent(
              points[i].gaussian_exponent, points[j].gaussian_exponent), magnitude(displacement));
          const double normal_projection = dot(points[j].normal, displacement);
          const double d = kernel.radial_coefficient*normal_projection;
          if (!conductor) {
            // dS'ij=dGij*Fj+Gij*dFj and dBij=dDij*A0_j*Fj+Dij*A0_j*dFj.
            // These column-weight terms also apply to points with the same
            // owner; only their direct relative-position response vanishes.
            exposure_response[j] += -z[i]*amplitudes[j]*kernel.potential +
                                    ell[i]*w[j]*points[j].base_area*d;
          }
          const std::size_t owner_j = points[j].atom_index;
          if (owner_i != owner_j) {
            Vec3 value = displacement*(z[i]*charges[j]*kernel.radial_coefficient);
            if (!conductor) {
              // At r=0 this derivative is kappa(0)*n_j; it must not be skipped.
              const Vec3 d_derivative = points[j].normal*kernel.radial_coefficient +
                  displacement*(kernel.radial_derivative_over_distance*normal_projection);
              value += d_derivative*(ell[i]*w[j]*points[j].base_area*points[j].exposure);
            }
            result.gradient[owner_i] += value;
            result.gradient[owner_j] -= value;
          }
        }
        for (std::size_t a = 0; a < sources.size(); ++a) {
          if (a < moving_sources && a == owner_i) continue;
          const Vec3 displacement = points[i].position-sources[a].position;
          const auto kernel = gaussian_coulomb_kernel(
              points[i].gaussian_exponent, magnitude(displacement));
          const Vec3 value = displacement*(-response[i]*sources[a].charge*kernel.radial_coefficient);
          result.gradient[owner_i] += value;
          if (a < moving_sources) result.gradient[a] -= value;
        }
      }
      for (double coefficient : exposure_response)
        if (!std::isfinite(coefficient))
          throw std::overflow_error("SWIG exposure response overflow");
      const auto exposure_gradient = contract_swig_exposure_gradient(surface, exposure_response);
      const double energy_scale = 0.5*coulomb_prefactor*scale;
      for (std::size_t a = 0; a < result.gradient.size(); ++a) {
        result.gradient[a] = (result.gradient[a]+exposure_gradient[a])*energy_scale;
        if (!finite(result.gradient[a]))
          throw std::overflow_error("SWIG electrostatic gradient overflow");
      }
    }
  }
  return result;
}
} // namespace detail
} // namespace libsolvent

void SolventKernals::surface_layers(std::span<const libsolvent::SwigSurfacePoint> points,
                                    std::span<double> single, std::span<double> double_layer) {
  using namespace libsolvent;
  const std::size_t n = points.size();
  if (n && n > std::numeric_limits<std::size_t>::max()/n)
    throw std::length_error("SWIG layer size overflow");
  if (single.size() != n*n || double_layer.size() != n*n)
    throw std::invalid_argument("Expected two square SWIG matrices");
  if (!n) return;
  const auto before = std::less<const double*>{};
  if (before(single.data(), double_layer.data()+n*n) &&
      before(double_layer.data(), single.data()+n*n))
    throw std::invalid_argument("SWIG output buffers overlap");
  for (std::size_t i = 0; i < n; ++i) {
    const auto& p = points[i];
    if (!finite(p.position) || !finite(p.normal) || !(p.exposure > 0. && p.exposure <= 1.+1.e-12))
      throw std::invalid_argument("Expected finite SWIG points, normals and positive exposures");
    require_positive(p.radius, "Invalid SWIG sphere radius");
    require_positive(p.gaussian_exponent, "Invalid SWIG Gaussian exponent");
    const double self = p.gaussian_exponent*std::sqrt(2./pi);
    single[i*n+i] = self/p.exposure;
    double_layer[i*n+i] = -self/(2.*p.radius);
  }
  // Tile the lower triangle: one kernel per unordered pair, both source
  // normals. Blocking keeps the transposed writes close in memory.
  constexpr std::size_t tile = 32;
  for (std::size_t a = 0; a < n; a += tile)
    for (std::size_t b = 0; b <= a; b += tile)
      for (std::size_t i = a; i < std::min(a+tile,n); ++i)
        for (std::size_t j = b; j < std::min(b+tile,i); ++j) {
          const auto& x = points[i];
          const auto& y = points[j];
          const auto dr = x.position-y.position;
          const double r = detail::swig_distance(dr.x, dr.y, dr.z);
          const double z = detail::swig_combined_exponent(x.gaussian_exponent, y.gaussian_exponent);
          double potential, radial;
          if (z*r >= 8.) {
            // Both numerators round to unity; see swig_action_coefficient.
            potential = 1./r;
            radial = potential*potential*potential;
          } else {
            const auto k = detail::swig_gaussian_core(z,r);
            potential = k.potential;
            radial = k.radial_coefficient;
          }
          single[i*n+j] = single[j*n+i] = potential;
          double_layer[i*n+j] = radial*dot(y.normal,dr);
          double_layer[j*n+i] = -radial*dot(x.normal,dr);
        }
}
