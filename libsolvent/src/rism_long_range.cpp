#include "rism_long_range.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace libsolvent::detail {
namespace {
constexpr double boltzmann_ev = 8.617333262145e-5;
constexpr double coulomb_ev_angstrom = 14.3996454784255;
constexpr double four_pi = 12.566370614359172953850573533118;

Vec3 grid_position(const SolvationRequest &request, std::size_t cell) {
  const std::size_t n = std::max<std::size_t>(request.grid_points, 4);
  const double center = 0.5 * static_cast<double>(n - 1) * request.grid_spacing;
  return {static_cast<double>(cell % n) * request.grid_spacing - center +
              request.rism_grid_center.x,
          static_cast<double>((cell / n) % n) * request.grid_spacing - center +
              request.rism_grid_center.y,
          static_cast<double>(cell / (n * n)) * request.grid_spacing - center +
              request.rism_grid_center.z};
}

double source_tail(const SolvationRequest &request, const Vec3 &point,
                   double site_charge, double eta, double beta) {
  double value = 0.0;
  for_each_electrostatic_source(
      request, [&](const Vec3 &position, double charge) {
        const Vec3 displacement = point - position;
        const double radius =
            std::max(std::hypot(displacement.x, displacement.y, displacement.z),
                     request.rism_minimum_distance);
        value += -beta * coulomb_ev_angstrom * site_charge * charge / radius *
                 std::erf(radius / eta);
      });
  return value;
}

double ionic_tail(const SolvationRequest &request, const Vec3 &point,
                  double site_charge, double eta, double beta, double kappa) {
  const double dielectric = request.solvent.dielectric;
  double value = 0.0;
  for_each_electrostatic_source(
      request, [&](const Vec3 &position, double charge) {
        const Vec3 displacement = point - position;
        const double radius =
            std::max(std::hypot(displacement.x, displacement.y, displacement.z),
                     request.rism_minimum_distance);
        const double bracket = oz_screened_tail_bracket(radius, eta, kappa);
        value += -beta * coulomb_ev_angstrom * site_charge * charge /
                 (2.0 * dielectric * radius) * bracket;
      });
  return value;
}
} // namespace

bool oz_long_range_enabled(const SolvationRequest &request) {
  return request.rism_long_range_treatment != RismLongRangeTreatment::Disabled;
}

std::vector<double> make_oz_xvv_k0_charge_derivative(
    const SolvationRequest &request, std::size_t grid_points) {
  if (!request.rism_apply_xvv_k0_correction)
    return {};
  const std::size_t sites = request.solvent.rism_sites.size();
  if (sites == 0 || grid_points < 4)
    throw std::invalid_argument(
        "XVV k=0 correction requires RISM sites and at least four grid points");
  const bool has_background =
      request.solvent.rism_background_correction.size() == sites;
  const bool has_delhv0 = request.solvent.rism_delhv0.size() == sites;
  if (!has_background && !has_delhv0)
    return {};
  if (has_delhv0 && request.solvent.rism_species_charges.size() != sites)
    throw std::invalid_argument(
        "DELHV0 correction requires parent species charges");
  const double thermal = boltzmann_ev * request.solvent.temperature;
  const double charge_conversion =
      std::sqrt(thermal / coulomb_ev_angstrom);
  const double volume = std::pow(request.grid_spacing, 3) *
                        static_cast<double>(grid_points) *
                        static_cast<double>(grid_points) *
                        static_cast<double>(grid_points);
  if (!(thermal > 0.0) || !std::isfinite(charge_conversion) ||
      !(volume > 0.0) || !std::isfinite(volume))
    throw std::invalid_argument("XVV k=0 correction state is not representable");
  const double unit_charge_native_density = 1.0 / charge_conversion / volume;
  const double kappa = request.solvent.rism_inverse_debye_length;
  std::vector<double> correction(sites, 0.0);
  for (std::size_t site = 0; site < sites; ++site) {
    double spectral = 0.0;
    if (has_background) {
      spectral = request.solvent.rism_background_correction[site] *
                 unit_charge_native_density;
    } else if (has_delhv0 && kappa > 0.0) {
      const double species_charge_native =
          request.solvent.rism_species_charges[site] / charge_conversion;
      spectral =
          (request.solvent.rism_delhv0[site] -
           species_charge_native / request.solvent.dielectric * four_pi /
               (kappa * kappa)) *
          unit_charge_native_density;
    }
    // Amber inserts huvk0 directly into the unnormalised inverse FFT. The
    // Kokkos paths use the reciprocal normalization convention, so the
    // equivalent real-space value per unit Q is the same uniform coefficient.
    correction[site] = spectral;
    if (!std::isfinite(correction[site]))
      throw std::runtime_error("XVV k=0 charge derivative overflow");
  }
  return correction;
}

std::vector<double> make_oz_xvv_k0_correction(
    const SolvationRequest &request, std::size_t grid_points) {
  auto correction = make_oz_xvv_k0_charge_derivative(request, grid_points);
  if (correction.empty())
    return correction;
  double solute_charge = 0.0;
  for_each_electrostatic_source(
      request, [&](const Vec3 &, double charge) { solute_charge += charge; });
  if (!std::isfinite(solute_charge))
    throw std::invalid_argument("XVV k=0 solute charge is not finite");
  for (double &value : correction) {
    value *= solute_charge;
    if (!std::isfinite(value))
      throw std::runtime_error("XVV k=0 correction overflow");
  }
  return correction;
}

OzLongRangeMetadata make_oz_long_range_metadata(
    const SolvationRequest &request, std::size_t grid_points) {
  OzLongRangeMetadata metadata;
  metadata.enabled = oz_long_range_enabled(request);
  if (!metadata.enabled)
    return metadata;
  if (grid_points < 4)
    throw std::invalid_argument(
        "RISM long-range metadata requires at least four grid points");
  if (!(request.rism_charge_smearing > 0.0) ||
      !std::isfinite(request.rism_charge_smearing))
    throw std::invalid_argument(
        "RISM long-range charge smearing must be finite and positive");
  const double thermal = boltzmann_ev * request.solvent.temperature;
  if (!(thermal > 0.0) || !std::isfinite(thermal))
    throw std::invalid_argument(
        "RISM long-range thermal energy is not representable");
  const double volume = std::pow(request.grid_spacing, 3);
  if (!(volume > 0.0) || !std::isfinite(volume))
    throw std::invalid_argument(
        "RISM long-range grid volume is not representable");
  metadata.ionic = request.rism_long_range_treatment ==
                   RismLongRangeTreatment::IonicSolvent;
  metadata.grid_points = grid_points;
  metadata.beta = 1.0 / thermal;
  if (!std::isfinite(metadata.beta))
    throw std::invalid_argument(
        "RISM long-range inverse thermal energy is not representable");
  metadata.eta = request.rism_charge_smearing;
  metadata.kappa = request.solvent.rism_inverse_debye_length;
  metadata.dielectric = request.solvent.dielectric;
  metadata.volume = volume;
  metadata.minimum_distance = request.rism_minimum_distance;
  const double center =
      0.5 * static_cast<double>(grid_points - 1) * request.grid_spacing;
  metadata.grid_offset = {request.rism_grid_center.x - center,
                          request.rism_grid_center.y - center,
                          request.rism_grid_center.z - center};
  metadata.sources.reserve(electrostatic_source_count(request));
  metadata.charges.reserve(electrostatic_source_count(request));
  for_each_electrostatic_source(
      request, [&](const Vec3 &position, double charge) {
        if (!std::isfinite(position.x) || !std::isfinite(position.y) ||
            !std::isfinite(position.z) || !std::isfinite(charge))
          throw std::invalid_argument(
              "RISM long-range source coordinates and charges must be finite");
        metadata.sources.push_back(position);
        metadata.charges.push_back(charge);
      });
  return metadata;
}

bool oz_long_range_reciprocal_allowed(
    const OzLongRangeMetadata &metadata) {
  if (!metadata.enabled)
    return true;
  double total = 0.0, magnitude = 0.0;
  for (const double charge : metadata.charges) {
    total += charge;
    magnitude += std::abs(charge);
  }
  const double tolerance = 1e-8 * std::max(1.0, magnitude);
  return std::isfinite(total) && std::abs(total) <= tolerance;
}

OzLongRangeFields make_oz_long_range_fields(const SolvationRequest &request,
                                            std::size_t begin_cell,
                                            std::size_t cell_count,
                                            bool build_total) {
  if (!oz_long_range_enabled(request))
    return {};
  if (!(request.rism_charge_smearing > 0.0) ||
      !std::isfinite(request.rism_charge_smearing))
    throw std::invalid_argument(
        "RISM long-range charge smearing must be finite and positive");
  const auto metadata = make_oz_long_range_metadata(
      request, std::max<std::size_t>(request.grid_points, 4));
  const double eta = metadata.eta;
  const double beta = metadata.beta;
  const std::size_t sites = request.solvent.rism_sites.size();
  if (sites == 0)
    throw std::invalid_argument(
        "RISM long-range correction requires solvent sites");
  if (cell_count == 0)
    return {};
  if (sites > std::vector<double>().max_size() / cell_count)
    throw std::length_error(
        "RISM long-range fields exceed addressable storage");
  OzLongRangeFields fields;
  fields.direct.resize(sites * cell_count);
  const bool ionic = metadata.ionic && build_total;
  if (ionic)
    fields.total.resize(sites * cell_count);
  const double kappa = metadata.kappa;
  for (std::size_t site = 0; site < sites; ++site) {
    const double site_charge = request.solvent.rism_sites[site].charge;
    for (std::size_t local = 0; local < cell_count; ++local) {
      const Vec3 point = grid_position(request, begin_cell + local);
      const std::size_t index = site * cell_count + local;
      fields.direct[index] =
          source_tail(request, point, site_charge, eta, beta);
      if (ionic)
        fields.total[index] =
            ionic_tail(request, point, site_charge, eta, beta, kappa);
      if (!std::isfinite(fields.direct[index]) ||
          (ionic && !std::isfinite(fields.total[index])))
        throw std::runtime_error("RISM long-range asymptotic field overflow");
    }
  }
  return fields;
}
} // namespace libsolvent::detail
