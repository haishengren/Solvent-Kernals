#pragma once

#include "libsolvent/swig.hpp"
#include <span>

namespace SolventKernals {

// CPU SWIG collocation matrices for active points only. Supply nonoverlapping
// row-major n-by-n outputs. Lengths may use bohr or angstrom consistently;
// Gaussian exponents are inverse lengths. S includes diagonal 1/exposure,
// D is the source-normal derivative before multiplying by quadrature area.
// No runtime initialization or derivative/exposure lists are needed.
void surface_layers(std::span<const libsolvent::SwigSurfacePoint> points,
                    std::span<double> single, std::span<double> double_layer);

}  // namespace SolventKernals
