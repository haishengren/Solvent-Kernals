#pragma once

#include "types.hpp"

namespace libsolvent {

// Angstrom geometry and inverse-Angstrom Gaussian exponent. Every atom keeps
// all Lebedev points, including exposure == 0; no burial threshold is used.
struct SwigSurfacePoint {
  Vec3 position, normal;
  std::size_t atom_index{0};
  double radius{0.0};
  double base_area{0.0}; // unattenuated w_i*R_i^2, Angstrom^2
  double exposure{0.0}; // F_i in [0,1]; effective area = base_area*F_i
  double gaussian_exponent{0.0};
};

// Each entry contributes +derivative to its point's owner and -derivative to
// other_atom. Products are differentiated without division by exposure.
struct SwigExposureDerivative {
  std::size_t point_index{0}, other_atom{0};
  Vec3 derivative;
};

struct SwigSurface {
  std::vector<SwigSurfacePoint> points;
  std::vector<SwigExposureDerivative> exposure_derivatives;
  std::size_t atom_count{0};
};

// Uses the same electrostatic radius choice as the hard-sphere cavity:
// intrinsic parameterized SMD Coulomb radii with no probe, otherwise supplied
// Atom::radius + solvent.probe_radius. Density-driven cavities are rejected.
SwigSurface swig_cavity_surface(const SolvationRequest& request);

std::vector<Vec3> contract_swig_exposure_gradient(
    const SwigSurface& surface, const std::vector<double>& coefficients);

struct GaussianCoulombKernel {
  double potential{0.0}; // erf(zeta*r)/r, including its finite r=0 limit
  double radial_coefficient{0.0}; // -G'(r)/r
  double radial_derivative_over_distance{0.0}; // coefficient'(r)/r
};

// The point-source exponent is the surface exponent itself. For two surface
// Gaussians use the combined exponent from the function below.
GaussianCoulombKernel gaussian_coulomb_kernel(double exponent, double distance);
double combined_gaussian_exponent(double first, double second);

} // namespace libsolvent
