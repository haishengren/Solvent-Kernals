#include <SolventKernals/CosmoEnergyBound.hpp>
#include "continuum_boundary.hpp"
#include "swig_matrix_free.hpp"
#include "libsolvent/rism.hpp"
#include "continuum_calibration_internal.hpp"
#include "libsolvent/parallel.hpp"
#include "rism_oz_internal.hpp"

#include <stdexcept>

namespace libsolvent::detail {

void agree_oz_mpi_compilation() {
  throw std::runtime_error(
      "this CUDA build was configured with LIBSOLVENT_CUDA_RISM_ONLY; "
      "the Ornstein-Zernike MPI path is unavailable");
}

void agree_oz_request_before_validation(const SolvationRequest&) {
  throw std::runtime_error(
      "this CUDA build was configured with LIBSOLVENT_CUDA_RISM_ONLY; "
      "the Ornstein-Zernike MPI path is unavailable");
}

std::vector<Vec3> oz_gradient_from_density(
    const SolvationRequest&, const std::vector<double>&, std::size_t) {
  throw std::runtime_error(
      "this CUDA build was configured with LIBSOLVENT_CUDA_RISM_ONLY; "
      "OZ density gradient is unavailable");
}

ContinuumCapacityCalibration calibrate_hard_sphere_boundary_capacity(
    const SolvationRequest&, const ContinuumCalibrationOptions&) {
  throw std::runtime_error(
      "this CUDA build was configured with LIBSOLVENT_CUDA_RISM_ONLY; "
      "continuum capacity calibration is unavailable");
}

ContinuumCapacityCalibration calibrate_swig_boundary_capacity(
    const SolvationRequest&, const ContinuumCalibrationOptions&) {
  throw std::runtime_error(
      "this CUDA build was configured with LIBSOLVENT_CUDA_RISM_ONLY; "
      "SWIG capacity calibration is unavailable");
}

SolvationResult solve_matrix_free_continuum_electrostatics(
    const SolvationRequest&, bool) {
  throw std::runtime_error(
      "this CUDA build was configured with LIBSOLVENT_CUDA_RISM_ONLY; "
      "continuum MatrixFree is unavailable");
}

SolvationResult solve_swig_matrix_free_electrostatics(
    const SolvationRequest&, bool, bool, SwigReciprocalWork*) {
  throw std::runtime_error(
      "this CUDA build was configured with LIBSOLVENT_CUDA_RISM_ONLY; "
      "SWIG MatrixFree is unavailable");
}

}  // namespace libsolvent::detail

namespace libsolvent {

SolvationResult solve_rism3d_oz(const SolvationRequest&) {
  throw std::runtime_error(
      "this CUDA build was configured with LIBSOLVENT_CUDA_RISM_ONLY; "
      "the Ornstein-Zernike path is unavailable");
}

}  // namespace libsolvent


namespace SolventKernals::research {
CosmoBoundResult cosmo_energy_bound(const libsolvent::SolvationRequest&, CosmoBoundOptions) {
  throw std::runtime_error("the SWIG COSMO energy bound is unavailable in a RISM-only build");
}
} // namespace SolventKernals::research
