#include "libsolvent/solvent.hpp"
#include "smd_database.hpp"
#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace libsolvent {
namespace {
std::string normalize(std::string value) {
  std::string normalized;
  normalized.reserve(value.size());
  bool pending_space = false;
  for (const unsigned char character : value) {
    if (std::isspace(character)) {
      if (!normalized.empty()) pending_space = true;
      continue;
    }
    if (pending_space) {
      normalized.push_back(' ');
      pending_space = false;
    }
    normalized.push_back(static_cast<char>(std::tolower(character)));
  }
  return normalized;
}

SolventParameters smd_record(const std::string& canonical_name,
                             double dielectric, double refractive_index,
                             double acidity, double basicity,
                             double macroscopic_surface_tension,
                             double aromaticity = 0.0,
                             double halogenicity = 0.0) {
  SolventParameters parameters;
  parameters.name = canonical_name;
  parameters.dielectric = dielectric;
  parameters.probe_radius = 1.4;
  parameters.temperature = 298.15;
  parameters.surface_tension = 0.004;
  parameters.smd_parameterized = true;
  parameters.smd_refractive_index = refractive_index;
  parameters.smd_hbond_acidity = acidity;
  parameters.smd_hbond_basicity = basicity;
  parameters.smd_aromaticity = aromaticity;
  parameters.smd_halogenicity = halogenicity;
  parameters.smd_macroscopic_surface_tension = macroscopic_surface_tension;
  return parameters;
}
}

SolventParameters solvent_parameters(const std::string& name) {
  const auto key = normalize(name);
  SolventParameters parameters;
  parameters.probe_radius = 1.4;
  parameters.temperature = 298.15;
  parameters.smd_parameterized = true;
  if (key == "water" || key == "h2o") {
    parameters.name = "water";
    parameters.dielectric = 78.3553;
    parameters.surface_tension = 0.0050;
    // Minnesota solvent descriptor database (water special case in SMD).
    parameters.smd_refractive_index = 1.3328;
    parameters.smd_hbond_acidity = 0.82;
    parameters.smd_hbond_basicity = 0.35;
    parameters.smd_aromaticity = 0.0;
    parameters.smd_halogenicity = 0.0;
    parameters.smd_macroscopic_surface_tension = 103.62;
    return parameters;
  }
  if (key == "methanol" || key == "meoh") {
    parameters.name = "methanol";
    parameters.dielectric = 32.613;
    parameters.surface_tension = 0.0044;
    parameters.smd_refractive_index = 1.3288;
    parameters.smd_hbond_acidity = 0.43;
    parameters.smd_hbond_basicity = 0.47;
    parameters.smd_macroscopic_surface_tension = 31.77;
    return parameters;
  }
  if (key == "acetonitrile" || key == "mecn") {
    parameters.name = "acetonitrile";
    parameters.dielectric = 35.688;
    parameters.surface_tension = 0.0042;
    parameters.smd_refractive_index = 1.3442;
    parameters.smd_hbond_acidity = 0.07;
    parameters.smd_hbond_basicity = 0.32;
    parameters.smd_macroscopic_surface_tension = 41.25;
    return parameters;
  }
  if (key == "benzene") {
    parameters.name = "benzene";
    parameters.dielectric = 2.2706;
    parameters.surface_tension = 0.0030;
    parameters.smd_refractive_index = 1.5011;
    parameters.smd_hbond_acidity = 0.00;
    parameters.smd_hbond_basicity = 0.14;
    parameters.smd_aromaticity = 1.0;
    parameters.smd_macroscopic_surface_tension = 40.62;
    return parameters;
  }
  if (key == "acetone") {
    parameters.name = "acetone";
    parameters.dielectric = 20.493;
    parameters.surface_tension = 0.0040;
    parameters.smd_refractive_index = 1.3588;
    parameters.smd_hbond_acidity = 0.04;
    parameters.smd_hbond_basicity = 0.49;
    parameters.smd_macroscopic_surface_tension = 33.77;
    return parameters;
  }
  if (key == "ethanol" || key == "etoh") {
    parameters.name = "ethanol";
    parameters.dielectric = 24.852;
    parameters.surface_tension = 0.0044;
    parameters.smd_refractive_index = 1.3611;
    parameters.smd_hbond_acidity = 0.37;
    parameters.smd_hbond_basicity = 0.48;
    parameters.smd_macroscopic_surface_tension = 31.62;
    return parameters;
  }
  if (key == "chloroform" || key == "chcl3") {
    parameters.name = "chloroform";
    parameters.dielectric = 4.7113;
    parameters.surface_tension = 0.0028;
    parameters.smd_refractive_index = 1.4459;
    parameters.smd_hbond_acidity = 0.15;
    parameters.smd_hbond_basicity = 0.02;
    parameters.smd_halogenicity = 0.750;
    parameters.smd_macroscopic_surface_tension = 38.39;
    return parameters;
  }
  if (key == "dimethyl sulfoxide" || key == "dimethylsulfoxide" || key == "dmso") {
    parameters.name = "dmso";
    parameters.dielectric = 46.826;
    parameters.surface_tension = 0.0043;
    parameters.smd_refractive_index = 1.4783;
    parameters.smd_hbond_acidity = 0.00;
    parameters.smd_hbond_basicity = 0.88;
    parameters.smd_macroscopic_surface_tension = 61.78;
    return parameters;
  }
  if (key == "dimethylformamide" || key == "dmf") {
    parameters.name = "dmf";
    parameters.dielectric = 37.219;
    parameters.surface_tension = 0.0038;
    parameters.smd_refractive_index = 1.4305;
    parameters.smd_hbond_acidity = 0.00;
    parameters.smd_hbond_basicity = 0.74;
    parameters.smd_macroscopic_surface_tension = 49.56;
    return parameters;
  }
  if (key == "tetrahydrofuran" || key == "thf") {
    parameters.name = "thf";
    parameters.dielectric = 7.4257;
    parameters.surface_tension = 0.0026;
    parameters.smd_refractive_index = 1.4050;
    parameters.smd_hbond_acidity = 0.00;
    parameters.smd_hbond_basicity = 0.48;
    parameters.smd_macroscopic_surface_tension = 39.44;
    return parameters;
  }
  // Common records and aliases keep the original stable canonical names.
  // The complete generated Minnesota table below supplies every remaining
  // database entry without requiring an external runtime data file.
  if (key == "acetic acid") {
    return smd_record("acetic acid", 6.2528, 1.3720, 0.61, 0.44, 39.01);
  }
  if (key == "acetophenone") {
    return smd_record("acetophenone", 17.44, 1.5372, 0.00, 0.48, 56.19, 0.667);
  }
  if (key == "aniline") {
    return smd_record("aniline", 6.8882, 1.5863, 0.26, 0.41, 60.62, 0.857);
  }
  if (key == "anisole") {
    return smd_record("anisole", 4.2247, 1.5174, 0.00, 0.29, 50.52, 0.750);
  }
  if (key == "benzaldehyde") {
    return smd_record("benzaldehyde", 18.220, 1.5463, 0.00, 0.39, 54.69, 0.857);
  }
  if (key == "benzonitrile") {
    return smd_record("benzonitrile", 25.592, 1.5289, 0.00, 0.33, 55.83, 0.750);
  }
  if (key == "bromobenzene") {
    return smd_record("bromobenzene", 5.3954, 1.5597, 0.00, 0.09, 50.72, 0.857, 0.143);
  }
  if (key == "carbon disulfide" || key == "cs2") {
    return smd_record("carbon disulfide", 2.6105, 1.6319, 0.00, 0.07, 45.45);
  }
  if (key == "carbon tetrachloride" || key == "ccl4") {
    return smd_record("carbon tetrachloride", 2.2280, 1.4601, 0.00, 0.00, 38.04, 0.0, 0.800);
  }
  if (key == "chlorobenzene") {
    return smd_record("chlorobenzene", 5.6968, 1.5241, 0.00, 0.07, 47.48, 0.857, 0.143);
  }
  if (key == "cyclohexane") {
    return smd_record("cyclohexane", 2.0165, 1.4266, 0.00, 0.00, 35.48);
  }
  if (key == "cyclohexanone") {
    return smd_record("cyclohexanone", 15.619, 1.4507, 0.00, 0.56, 49.76);
  }
  if (key == "dichloromethane" || key == "methylene chloride" || key == "dcm") {
    return smd_record("dichloromethane", 8.93, 1.4242, 0.10, 0.05, 39.15, 0.0, 0.667);
  }
  if (key == "diethyl ether" || key == "ether") {
    return smd_record("diethyl ether", 4.2400, 1.3526, 0.00, 0.41, 23.96);
  }
  if (key == "ethyl acetate" || key == "ethyl ethanoate") {
    return smd_record("ethyl acetate", 5.9867, 1.3723, 0.00, 0.45, 33.67);
  }
  if (key == "formamide") {
    return smd_record("formamide", 108.94, 1.4472, 0.62, 0.60, 82.08);
  }
  if (key == "n-hexane" || key == "hexane") {
    return smd_record("n-hexane", 1.8819, 1.3749, 0.00, 0.00, 25.75);
  }
  if (key == "nitrobenzene") {
    return smd_record("nitrobenzene", 34.809, 1.5562, 0.00, 0.28, 57.54, 0.667);
  }
  if (key == "pyridine") {
    return smd_record("pyridine", 12.978, 1.5095, 0.00, 0.52, 52.62, 0.833);
  }
  if (key == "toluene") {
    return smd_record("toluene", 2.3741, 1.4961, 0.00, 0.14, 40.20, 0.857);
  }
  if (key == "1-propanol" || key == "propanol" || key == "n-propanol") {
    return smd_record("1-propanol", 20.524, 1.3850, 0.37, 0.48, 33.57);
  }
  if (key == "2-propanol" || key == "isopropanol" || key == "ipa") {
    return smd_record("2-propanol", 19.264, 1.3776, 0.33, 0.56, 30.13);
  }
  if (key == "1-butanol" || key == "butanol") {
    return smd_record("1-butanol", 17.332, 1.3993, 0.37, 0.48, 35.88);
  }
  if (key == "dimethylacetamide" || key == "dma") {
    return smd_record("dimethylacetamide", 37.781, 1.4380, 0.00, 0.78, 47.62);
  }
  for (const auto& record : detail::kSmdDatabase) {
    if (normalize(record.name) == key) {
      return smd_record(record.name, record.dielectric, record.refractive_index,
                        record.hbond_acidity, record.hbond_basicity,
                        record.macroscopic_surface_tension, record.aromaticity,
                        record.halogenicity);
    }
  }
  throw std::invalid_argument("unknown solvent: " + name + "; use available_solvents() to list built-ins");
}

std::vector<std::string> available_solvents() {
  std::vector<std::string> names = {"water", "methanol", "acetonitrile", "benzene", "acetone", "ethanol",
          "chloroform", "dmso", "dmf", "thf", "acetic acid", "acetophenone",
          "aniline", "anisole", "benzaldehyde", "benzonitrile", "bromobenzene",
          "carbon disulfide", "carbon tetrachloride", "chlorobenzene", "cyclohexane",
          "cyclohexanone", "dichloromethane", "diethyl ether", "ethyl acetate",
          "formamide", "n-hexane", "nitrobenzene", "pyridine", "toluene",
          "1-propanol", "2-propanol", "1-butanol", "dimethylacetamide"};
  for (const auto& record : detail::kSmdDatabase) {
    if (std::none_of(names.begin(), names.end(), [&](const std::string& name) {
          return normalize(name) == normalize(record.name);
        })) {
      names.emplace_back(record.name);
    }
  }
  return names;
}

SolventParameters rism_solvent_parameters(const std::string& name) {
  const auto key = normalize(name);
  // The constants below are the converted site records in the pinned Amber
  // XVV fixtures under 下载的参考文献/rism.  Densities are site number
  // densities in A^-3; sigma is in A and epsilon in eV.  The corresponding
  // radial susceptibility is deliberately not guessed here: callers must
  // load the XVV file generated for the same model and thermodynamic state.
  if (key == "tip3p" || key == "water" || key == "h2o" ||
      key == "water tip3p" || key == "water-tip3p" || key == "tip3p water") {
    auto parameters = solvent_parameters("water");
    parameters.name = "tip3p";
    parameters.dielectric = 78.497;
    parameters.temperature = 298.0;
    parameters.rism_compressibility = 2.0439079274754728;
    parameters.rism_charge_smearing = 1.0;
    parameters.rism_sites = {
        {"O", -0.8339976454356962, 0.03330000709632, 1.5,
         3.150752406575124, 0.0065913053219341915},
        {"H", 0.4169988227178481, 0.06660001419264, 1.5, 0.0, 0.0}};
    return parameters;
  }
  if (key == "spc" || key == "spc water" || key == "spc-water" ||
      key == "spc/e" || key == "spce" || key == "spc e") {
    auto parameters = solvent_parameters("water");
    parameters.name = "spc";
    parameters.dielectric = 78.497;
    parameters.temperature = 298.0;
    parameters.rism_compressibility = 1.9483643405526700;
    parameters.rism_charge_smearing = 1.0;
    parameters.rism_sites = {
        {"O", -0.8475976077716255, 0.03330000709632, 1.5,
         3.1657195050398816, 0.006734406029581445},
        {"H", 0.4237988036838848, 0.06660001419264, 1.5, 0.0, 0.0}};
    return parameters;
  }
  throw std::invalid_argument("unknown 3D-RISM solvent preset: " + name +
                              "; use available_rism_solvents() to list built-ins");
}

std::vector<std::string> available_rism_solvents() {
  return {"tip3p", "spc"};
}

std::string smd_database_source_sha256() {
  return std::string(detail::kSmdDatabaseSourceSha256);
}

std::size_t smd_database_record_count() {
  return detail::kSmdDatabaseRecordCount;
}
} // namespace libsolvent
