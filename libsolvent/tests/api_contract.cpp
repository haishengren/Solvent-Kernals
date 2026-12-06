#include "libsolvent/libsolvent.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

libsolvent::SolvationRequest proton_request() {
  using namespace libsolvent;
  Molecule proton{{{1, 1.0, 1.5, {0.0, 0.0, 0.0}}}};
  SolvationRequest request{proton, solvent_parameters("water"), ModelKind::RISM3D,
                           DerivativeLevel::Energy, 8};
  // These checks exercise the legacy convolution-kernel contract.
  request.rism_equation = RismEquation::ReferenceFunctional;
  return request;
}

bool catches_invalid_kernel_shape() {
  auto request = proton_request();
  request.parallel.backend = libsolvent::ParallelBackend::Serial;
  request.solvent.rism_convolution_kernel = {1.0};
  try {
    (void)libsolvent::solve(request);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

bool rejects_mpi_continuum() {
  using namespace libsolvent;
  Molecule proton{{{1, 1.0, 1.5, {0.0, 0.0, 0.0}}}};
  SolvationRequest request{proton, solvent_parameters("water"), ModelKind::IEFPCM,
                           DerivativeLevel::Energy, 8};
  request.parallel.backend = ParallelBackend::MPI;
  try {
    (void)solve(request);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

bool rejects_uninitialized_kokkos() {
  auto request = proton_request();
  request.parallel.backend = libsolvent::ParallelBackend::Kokkos;
  try {
    (void)libsolvent::solve(request);
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

bool rejects_invalid_common_options() {
  auto request = proton_request();
  request.grid_spacing = 0.0;
  try {
    (void)libsolvent::solve(request);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

bool rejects_invalid_density() {
  auto request = proton_request();
  request.electron_density.push_back({{0.0, 0.0, 0.0}, -1.0, 1.0});
  try {
    (void)libsolvent::solve(request);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

bool rejects_invalid_bond() {
  auto request = proton_request();
  request.model = libsolvent::ModelKind::SMD;
  request.molecule.bonds.push_back({0, 1, 1});
  try {
    (void)libsolvent::solve(request);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

bool exposes_minnesota_solvent_records() {
  for (const char* name : {"pyridine", "dcm", "ethyl acetate", "toluene", "ipa"}) {
    try {
      const auto parameters = libsolvent::solvent_parameters(name);
      if (!parameters.smd_parameterized || parameters.dielectric <= 0.0 ||
          parameters.smd_refractive_index <= 0.0) {
        return false;
      }
    } catch (const std::exception&) {
      return false;
    }
  }
  return true;
}

bool exposes_rism_site_presets() {
  using namespace libsolvent;
  const auto names = available_rism_solvents();
  if (names.size() != 2 || names[0] != "tip3p" || names[1] != "spc")
    return false;
  for (const char *name : {"tip3p", "WATER", "WATER-TIP3P", "spc", "SPC/E"}) {
    try {
      const auto parameters = rism_solvent_parameters(name);
      if (parameters.rism_sites.size() != 2 ||
          parameters.rism_sites[0].bulk_density <= 0.0 ||
          parameters.rism_sites[1].bulk_density <= 0.0 ||
          parameters.rism_sites[0].charge >= 0.0 ||
          parameters.rism_sites[1].charge <= 0.0 ||
          parameters.rism_sites[0].lj_sigma <= 0.0 ||
          parameters.rism_sites[0].lj_epsilon <= 0.0 ||
          !parameters.rism_bulk_susceptibility.empty() ||
          !parameters.rism_radial_susceptibility.values.empty())
        return false;
    } catch (const std::exception&) {
      return false;
    }
  }
  try {
    (void)rism_solvent_parameters("unavailable-solvent");
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

bool smd_water_special_case_is_case_insensitive() {
  using namespace libsolvent;
  Molecule methane{{{6, 0.0, 1.70, {0.0, 0.0, 0.0}}}};
  SolvationRequest reference{methane, solvent_parameters("water"),
                             ModelKind::SMD, DerivativeLevel::Energy, 64};
  reference.parallel.backend = ParallelBackend::Serial;
  const double reference_energy = solve(reference).energy;
  for (const char* spelling : {"WATER", " Water ", "H2O", " h2o "}) {
    auto request = reference;
    request.solvent.name = spelling;
    const double energy = solve(request).energy;
    if (std::abs(energy - reference_energy) > 1e-12)
      return false;
  }
  return true;
}

bool rejects_invalid_parameterized_smd_descriptors() {
  using namespace libsolvent;
  Molecule carbon{{{6, 0.0, 1.70, {0.0, 0.0, 0.0}}}};
  SolvationRequest reference{carbon, solvent_parameters("benzene"),
                             ModelKind::SMD, DerivativeLevel::Energy, 64};
  reference.parallel.backend = ParallelBackend::Serial;
  reference.smd_radii_mode = SmdRadiiMode::AtomProvided;
  try {
    (void)solve(reference);
  } catch (...) {
    return false;
  }
  const auto rejected = [&](auto update) {
    auto request = reference;
    update(request.solvent);
    try {
      (void)solve(request);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  return rejected([](SolventParameters& solvent) {
           solvent.smd_hbond_acidity = -1.0;
         }) &&
         rejected([](SolventParameters& solvent) {
           solvent.smd_hbond_basicity = -1.0;
         }) &&
         rejected([](SolventParameters& solvent) {
           solvent.smd_macroscopic_surface_tension = -1.0;
         }) &&
         rejected([](SolventParameters& solvent) {
           solvent.smd_macroscopic_surface_tension = 0.0;
         }) &&
         rejected([](SolventParameters& solvent) {
           solvent.smd_aromaticity = 1.001;
         }) &&
         rejected([](SolventParameters& solvent) {
           solvent.smd_halogenicity = 1.001;
         });
}

bool direct_model_objects_match_unified_solver() {
  using namespace libsolvent;
  Molecule methane{{{6, 0.0, 1.70, {0.0, 0.0, 0.0}}}};
  const ModelKind models[] = {ModelKind::IEFPCM, ModelKind::COSMO,
                              ModelKind::SMD, ModelKind::RISM3D};
  const char* names[] = {"IEFPCM", "COSMO", "SMD", "3D-RISM"};
  for (std::size_t i = 0; i < 4; ++i) {
    SolvationRequest request{methane, solvent_parameters("water"), models[i],
                             DerivativeLevel::Gradient, 16};
    request.parallel.backend = ParallelBackend::Serial;
    request.grid_points = 6;
    request.max_iterations = 120;
    request.rism_equation = RismEquation::ReferenceFunctional;
    auto object = make_model(models[i]);
    if (!object || object->name() != names[i]) return false;
    const auto unified = solve(request);
    const auto direct = object->compute(request);
    if (std::abs(unified.energy - direct.energy) > 1e-12 ||
        unified.gradient.size() != direct.gradient.size())
      return false;
    for (std::size_t atom = 0; atom < unified.gradient.size(); ++atom) {
      if (std::abs(unified.gradient[atom].x - direct.gradient[atom].x) > 1e-12 ||
          std::abs(unified.gradient[atom].y - direct.gradient[atom].y) > 1e-12 ||
          std::abs(unified.gradient[atom].z - direct.gradient[atom].z) > 1e-12)
        return false;
    }
  }

  auto wrong_object = make_model(ModelKind::IEFPCM);
  SolvationRequest wrong_request{methane, solvent_parameters("water"),
                                 ModelKind::COSMO, DerivativeLevel::Energy, 16};
  wrong_request.parallel.backend = ParallelBackend::Serial;
  try {
    (void)wrong_object->compute(wrong_request);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  if (!catches_invalid_kernel_shape()) {
    std::cerr << "invalid convolution-kernel shape was accepted\n";
    return 1;
  }
  if (!rejects_mpi_continuum()) {
    std::cerr << "MPI continuum request was accepted\n";
    return 1;
  }
  if (!rejects_uninitialized_kokkos()) {
    std::cerr << "uninitialized Kokkos request was accepted\n";
    return 1;
  }
  if (!rejects_invalid_common_options()) {
    std::cerr << "invalid common options were accepted\n";
    return 1;
  }
  if (!rejects_invalid_density()) {
    std::cerr << "invalid electron density was accepted\n";
    return 1;
  }
  if (!rejects_invalid_bond()) {
    std::cerr << "invalid bond indices were accepted\n";
    return 1;
  }
  if (!exposes_minnesota_solvent_records()) {
    std::cerr << "Minnesota solvent records are unavailable\n";
    return 1;
  }
  if (!exposes_rism_site_presets()) {
    std::cerr << "3D-RISM site presets are unavailable or contain a response\n";
    return 1;
  }
  if (!smd_water_special_case_is_case_insensitive()) {
    std::cerr << "SMD water special case is case-sensitive\n";
    return 1;
  }
  if (!rejects_invalid_parameterized_smd_descriptors()) {
    std::cerr << "invalid parameterized SMD descriptors were accepted\n";
    return 1;
  }
  if (!direct_model_objects_match_unified_solver()) {
    std::cerr << "direct model objects disagree with unified solve()\n";
    return 1;
  }
  return 0;
}
