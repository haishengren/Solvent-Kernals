#include <SolventKernals/OzField.hpp>
#include <SolventKernals/OzPressure.hpp>
#include <SolventKernals/KhChargingPath.hpp>
#include <SolventKernals/OzTwoGrid.hpp>
#include <SolventKernals/CosmoEnergyBound.hpp>
#include <SolventKernals/CosmoResponseFamily.hpp>
#include <SolventKernals/OzLinearResponse.hpp>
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
CosmoResponseFamily build_cosmo_response_family(const libsolvent::SolvationRequest&,
    const std::vector<libsolvent::Vec3>&, CosmoFamilyOptions) {
  throw std::runtime_error("the SWIG COSMO response family is unavailable in a RISM-only build");
}
CosmoResponseFamily build_cosmo_response_family(const libsolvent::SolvationRequest&,
    const CosmoSourceModes&, CosmoFamilyOptions) {
  throw std::runtime_error("the SWIG COSMO response family is unavailable in a RISM-only build");
}

struct KhChargingPath::Impl {};
KhChargingPath::KhChargingPath(const libsolvent::SolvationRequest&,const std::vector<double>&) {
  throw std::runtime_error("KH charging requires the full OZ build");
}
KhChargingPath::~KhChargingPath()=default;
KhChargingPath::KhChargingPath(KhChargingPath&&) noexcept=default;
KhChargingPath& KhChargingPath::operator=(KhChargingPath&&) noexcept=default;
ChargingWindow KhChargingPath::window(double) const {throw std::logic_error("no KH charging path");}
void KhChargingPath::add_anchor(double){throw std::logic_error("no KH charging path");}
std::size_t KhChargingPath::anchor_count() const {throw std::logic_error("no KH charging path");}
ChargingRelaxation KhChargingPath::relaxation() const {throw std::logic_error("no KH charging path");}
struct OzLinearResponse::Impl {};
OzLinearResponse::OzLinearResponse(const libsolvent::SolvationRequest&) {
  throw std::runtime_error("OZ linear response is unavailable in a RISM-only build");
}
OzLinearResponse::~OzLinearResponse()=default;
OzLinearResponse::OzLinearResponse(OzLinearResponse&&) noexcept=default;
OzLinearResponse& OzLinearResponse::operator=(OzLinearResponse&&) noexcept=default;
const libsolvent::SolvationResult& OzLinearResponse::base() const {
  throw std::logic_error("no prepared OZ linear response");
}
std::size_t OzLinearResponse::responsive_cells() const {
  throw std::logic_error("no prepared OZ linear response");
}
OzTangentResult OzLinearResponse::apply(const std::vector<libsolvent::Vec3>&,OzTangentOptions) {
  throw std::logic_error("no prepared OZ linear response");
}
CosmoBoundResult cosmo_energy_bound(const libsolvent::SolvationRequest&, CosmoBoundOptions) {
  throw std::runtime_error("the SWIG COSMO energy bound is unavailable in a RISM-only build");
}
} // namespace SolventKernals::research

libsolvent::OzTwoGridEstimate libsolvent::oz_two_grid_energy(
    const SolvationRequest &, std::size_t) {
  throw std::logic_error("Two-grid OZ requires the full FFT build");
}

libsolvent::OzTwoGridEstimate libsolvent::oz_field_two_grid_energy(
    const SolvationRequest &, const std::vector<double> &, const std::vector<double> &,
    std::size_t, const std::vector<std::size_t> &) {
  throw std::logic_error("External KH fields require the full FFT build");
}

libsolvent::OzTwoGridEstimate libsolvent::oz_periodic_two_grid_energy(
    const SolvationRequest &, std::size_t, const std::vector<std::size_t> &) {
  throw std::logic_error("Periodic KH requires the full FFT build");
}

libsolvent::SolvationResult libsolvent::oz_periodic_kh(
    const SolvationRequest &, const std::vector<std::size_t> &) {
  throw std::logic_error("Periodic KH requires the full FFT build");
}

libsolvent::OzPeriodicWork libsolvent::oz_periodic_work(
    const SolvationRequest &, const std::vector<std::size_t> &, double, bool) {
  throw std::logic_error("Periodic work requires the full FFT build");
}

libsolvent::OzPackingCycle libsolvent::oz_packing_cycle(
    const SolvationRequest &, const std::vector<std::size_t> &, double, bool) {
  throw std::logic_error("Packing cycle requires the full FFT build");
}

libsolvent::SolvationResult libsolvent::oz_periodic_pse2(
    const SolvationRequest &, const std::vector<std::size_t> &,
    const std::vector<double> &) {
  throw std::logic_error("Periodic PSE-2 requires the full FFT build");
}

libsolvent::SolvationResult libsolvent::oz_wca_cavity(const SolvationRequest &) {
  throw std::logic_error("WCA cavity requires the full FFT build");
}

libsolvent::OzFieldResult libsolvent::oz_pse2_field(
    const SolvationRequest &, const std::vector<double> &, const OzFieldResult *, bool,
    const std::vector<std::size_t> &, bool) {
  throw std::logic_error("External PSE-2 fields require the full FFT build");
}

libsolvent::OzFieldResult libsolvent::oz_kh_field(
    const SolvationRequest &, const std::vector<double> &, const OzFieldResult *, bool,
    const std::vector<std::size_t> &, bool) {
  throw std::logic_error("External KH fields require the full FFT build");
}
