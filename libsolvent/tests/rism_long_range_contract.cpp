#include "rism_long_range.hpp"
#include "libsolvent/solvent.hpp"

#include <cmath>
#include <iostream>
#include <limits>

namespace {

bool finite_vector(const std::vector<double>& values) {
  for (const double value : values)
    if (!std::isfinite(value)) return false;
  return true;
}

libsolvent::SolvationRequest request(bool neutral) {
  using namespace libsolvent;
  Molecule molecule;
  molecule.atoms.push_back({1, 1.0, 1.5, {0.0, 0.0, 0.0}});
  if (neutral)
    molecule.atoms.push_back({1, -1.0, 1.5, {1.0, 0.0, 0.0}});
  SolvationRequest result;
  result.model = ModelKind::RISM3D;
  result.rism_equation = RismEquation::OrnsteinZernike;
  result.molecule = molecule;
  result.grid_points = 8;
  result.grid_spacing = 0.5;
  result.rism_charge_smearing = 1.0;
  result.solvent = rism_solvent_parameters("tip3p");
  result.solvent.rism_inverse_debye_length = 0.8;
  result.solvent.rism_sites.resize(1);
  result.solvent.rism_sites[0].charge = 1.0;
  result.rism_long_range_treatment =
      RismLongRangeTreatment::IonicSolvent;
  return result;
}

}  // namespace

int main() {
  using namespace libsolvent;
  using namespace libsolvent::detail;
  auto charged = request(false);
  const auto charged_metadata = make_oz_long_range_metadata(charged, 8);
  if (oz_long_range_reciprocal_allowed(charged_metadata)) {
    std::cerr << "charged source incorrectly accepted by reciprocal path\n";
    return 1;
  }
  const auto charged_fields = make_oz_long_range_fields(charged, 0, 8 * 8 * 8);
  if (charged_fields.direct.size() != 512 ||
      charged_fields.total.size() != 512 ||
      !finite_vector(charged_fields.direct) ||
      !finite_vector(charged_fields.total)) {
    std::cerr << "ionic real-space tail is not finite or complete\n";
    return 1;
  }

  auto neutral = request(true);
  const auto neutral_metadata = make_oz_long_range_metadata(neutral, 8);
  if (!oz_long_range_reciprocal_allowed(neutral_metadata)) {
    std::cerr << "neutral source rejected by reciprocal path\n";
    return 1;
  }
  neutral.rism_long_range_treatment = RismLongRangeTreatment::NeutralSolvent;
  const auto neutral_fields = make_oz_long_range_fields(neutral, 0, 512);
  if (neutral_fields.direct.size() != 512 || !neutral_fields.total.empty() ||
      !finite_vector(neutral_fields.direct)) {
    std::cerr << "neutral real-space tail shape is wrong\n";
    return 1;
  }
  const double zero_kappa = oz_screened_tail_bracket(1.0, 1.0, 0.0);
  if (std::abs(zero_kappa - 2.0 * std::erf(1.0)) > 1e-14) {
    std::cerr << "zero-kappa screened bracket changed\n";
    return 1;
  }
  const double extreme = oz_screened_tail_bracket(1.0e6, 1.0e3, 1.0e3);
  if (!std::isfinite(extreme) || extreme < 0.0) {
    std::cerr << "extreme screened bracket is non-finite\n";
    return 1;
  }
  return 0;
}
