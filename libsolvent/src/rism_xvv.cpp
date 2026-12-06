#include "libsolvent/rism_io.hpp"
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <regex>
#include <stdexcept>
#include <utility>

namespace libsolvent {
namespace {
constexpr double boltzmann_ev = 8.617333262145e-5;
constexpr double coulomb_ev_angstrom = 14.3996454784255;

std::string trim(const std::string &text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos)
    return {};
  return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

struct Section {
  char kind{0};
  std::size_t width{0}, repeat{0};
  int scale{0};
  std::vector<std::string> fields;
};

std::size_t unsigned_integer(const std::string &value) {
  std::size_t result = 0;
  const auto [last, error] =
      std::from_chars(value.data(), value.data() + value.size(), result);
  if (error != std::errc{} || last != value.data() + value.size())
    throw std::invalid_argument("invalid or negative XVV integer: " + value);
  return result;
}

void parse_format(Section &section, std::string format) {
  format.erase(std::remove_if(format.begin(), format.end(),
                              [](unsigned char c) { return std::isspace(c); }),
               format.end());
  std::transform(format.begin(), format.end(), format.begin(),
                 [](unsigned char c) { return std::toupper(c); });
  // Single repeated edit descriptor, with optional Fortran P scale. Composite
  // formats are rejected explicitly rather than guessing field boundaries.
  static const std::regex grammar(
      R"(\((?:([+-]?[0-9]+)P,?)?([0-9]*)([AIEDF])([0-9]+)(?:\.([0-9]+))?(?:E[0-9]+)?\))");
  std::smatch match;
  if (!std::regex_match(format, match, grammar))
    throw std::invalid_argument("unsupported XVV Fortran format: " + format);
  section.repeat = match[2].str().empty() ? 1 : unsigned_integer(match[2]);
  section.kind = match[3].str()[0];
  section.width = unsigned_integer(match[4]);
  if (match[1].matched)
    section.scale = std::stoi(match[1]);
  if (section.repeat == 0 || section.width == 0 || section.scale < -308 ||
      section.scale > 308)
    throw std::invalid_argument("invalid XVV format width, repeat or scale");
}

std::vector<double> real_values(const std::map<std::string, Section> &sections,
                                const std::string &name, std::size_t count) {
  const auto found = sections.find(name);
  if (found == sections.end())
    throw std::invalid_argument("missing XVV section: " + name);
  const auto &section = found->second;
  if ((section.kind != 'E' && section.kind != 'D' && section.kind != 'F') ||
      section.fields.size() != count)
    throw std::invalid_argument("wrong XVV real format or value count in " +
                                name);
  std::vector<double> values;
  values.reserve(count);
  for (auto field : section.fields) {
    std::replace(field.begin(), field.end(), 'd', 'E');
    std::replace(field.begin(), field.end(), 'D', 'E');
    // Fortran may omit E for a three-digit exponent: 1.23456789-123.
    if (field.find_first_of("Ee") == std::string::npos) {
      const auto sign = field.find_last_of("+-");
      if (sign != std::string::npos && sign != 0)
        field.insert(sign, "E");
    }
    if (field.find('.') == std::string::npos)
      throw std::invalid_argument(
          "XVV real fields must have an explicit decimal point in " + name);
    std::size_t consumed = 0;
    double value = std::stod(field, &consumed);
    if (field.find_first_of("Ee") == std::string::npos && section.scale != 0)
      value *= std::pow(10.0, -section.scale);
    if (consumed != field.size() || !std::isfinite(value))
      throw std::invalid_argument("invalid or non-finite XVV value in " + name);
    values.push_back(value);
  }
  return values;
}

std::vector<double> optional_real_values(
    const std::map<std::string, Section> &sections, const std::string &name,
    std::size_t count) {
  if (sections.find(name) == sections.end()) return {};
  return real_values(sections, name, count);
}

std::vector<std::size_t>
integer_values(const std::map<std::string, Section> &sections,
               const std::string &name, std::size_t count) {
  const auto found = sections.find(name);
  if (found == sections.end())
    throw std::invalid_argument("missing XVV section: " + name);
  if (found->second.kind != 'I' || found->second.fields.size() != count)
    throw std::invalid_argument("wrong XVV integer format or value count in " +
                                name);
  std::vector<std::size_t> values;
  for (const auto &field : found->second.fields)
    values.push_back(unsigned_integer(field));
  return values;
}
} // namespace

AmberXvvData load_amber_xvv(const std::string &path) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("cannot open Amber XVV file: " + path);
  std::map<std::string, Section> sections;
  Section *current = nullptr;
  std::string line, version;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    // Keep data indentation: fixed field positions are significant.
    if (line.rfind("%VERSION", 0) == 0) {
      if (!version.empty())
        throw std::invalid_argument("duplicate XVV version header");
      static const std::regex stamp(R"(VERSION_STAMP\s*=\s*(V[0-9]+\.[0-9]+))");
      std::smatch match;
      if (!std::regex_search(line, match, stamp))
        throw std::invalid_argument("invalid XVV version header");
      version = match[1];
      if (version != "V0001.000" && version != "V0001.001")
        throw std::invalid_argument(
            "Amber XVV supports versions V0001.000 and V0001.001");
    } else if (line.rfind("%FLAG", 0) == 0) {
      const auto name = trim(line.substr(5));
      auto [position, inserted] = sections.try_emplace(name);
      if (name.empty() || !inserted)
        throw std::invalid_argument("empty or duplicate XVV section: " + name);
      current = &position->second;
    } else if (line.rfind("%COMMENT", 0) == 0 || trim(line).empty()) {
      continue;
    } else if (line.rfind("%FORMAT", 0) == 0) {
      if (!current || current->width != 0)
        throw std::invalid_argument("misplaced XVV format");
      parse_format(*current, line.substr(7));
    } else {
      if (!current || current->width == 0 || line[0] == '%')
        throw std::invalid_argument("misplaced XVV data");
      if (line.size() / current->width > current->repeat ||
          (line.size() % current->width != 0 &&
           line.size() / current->width == current->repeat))
        throw std::invalid_argument(
            "XVV data line exceeds format repeat count");
      for (std::size_t offset = 0; offset < line.size();
           offset += current->width) {
        const auto field = trim(line.substr(offset, current->width));
        if (!field.empty())
          current->fields.push_back(field);
      }
    }
  }
  if (!input.eof())
    throw std::runtime_error("error reading Amber XVV file: " + path);
  if (version.empty())
    throw std::invalid_argument("missing XVV version header");
  const auto pointers = integer_values(sections, "POINTERS", 3);
  const std::size_t samples = pointers[0], sites = pointers[1],
                    species = pointers[2];
  const auto maximum = std::vector<double>().max_size();
  if (samples < 2 || sites == 0 || species == 0 || species > sites ||
      sites > maximum / sites || samples > maximum / (sites * sites))
    throw std::invalid_argument("invalid XVV dimensions");
  const auto thermo = real_values(sections, "THERMO", 6);
  if (thermo[0] <= 0.0 || thermo[1] < 1.0 || thermo[3] < 0.0 ||
      thermo[4] <= 0.0 || thermo[2] < 0.0 || thermo[5] < 0.0)
    throw std::invalid_argument("invalid XVV thermodynamic state");
  const auto charge_sp = real_values(sections, "QSPV", sites);
  for (double charge : charge_sp)
    if (!std::isfinite(charge))
      throw std::invalid_argument("non-finite XVV species charge");
  AmberXvvData data;
  data.source_path = path;
  data.temperature = thermo[0];
  data.dielectric = thermo[1];
  data.compressibility = thermo[3];
  data.charge_smearing = thermo[5];
  data.inverse_debye_length = thermo[2];
  data.radial_grid_spacing = thermo[4];
  data.multiplicities = integer_values(sections, "MTV", sites);
  data.sites_per_species = integer_values(sections, "NVSP", species);
  std::size_t total = 0;
  for (auto count : data.sites_per_species) {
    if (count == 0 || count > sites - total)
      throw std::invalid_argument("invalid XVV species site counts");
    total += count;
  }
  if (total != sites)
    throw std::invalid_argument("XVV species site counts do not sum to NV");
  const auto density = real_values(sections, "RHOV", sites),
             charge = real_values(sections, "QV", sites),
             epsilon = real_values(sections, "EPSV", sites),
             rmin2 = real_values(sections, "RMIN2V", sites);
  const auto names = sections.find("ATOM_NAME");
  if (names == sections.end() || names->second.kind != 'A' ||
      names->second.fields.size() != sites)
    throw std::invalid_argument("missing or invalid XVV atom names");
  const double thermal = boltzmann_ev * data.temperature;
  const double charge_conversion = std::sqrt(thermal / coulomb_ev_angstrom);
  const double sigma_conversion = 2.0 / std::pow(2.0, 1.0 / 6.0);
  if (!std::isfinite(thermal) || thermal <= 0.0)
    throw std::invalid_argument("XVV temperature is not representable");
  data.species_charges.reserve(sites);
  for (double value : charge_sp) {
    const double converted = value * charge_conversion;
    if (!std::isfinite(converted))
      throw std::invalid_argument(
          "XVV species charge unit conversion overflow");
    data.species_charges.push_back(converted);
  }
  for (std::size_t site = 0; site < sites; ++site) {
    if (data.multiplicities[site] == 0 || density[site] <= 0.0 ||
        epsilon[site] < 0.0 || rmin2[site] < 0.0 ||
        (epsilon[site] > 0.0 && rmin2[site] == 0.0))
      throw std::invalid_argument(
          "invalid XVV site density, multiplicity or LJ parameters");
    const double q = charge[site] * charge_conversion,
                 e = epsilon[site] * thermal,
                 s = rmin2[site] * sigma_conversion;
    if (!std::isfinite(q) || !std::isfinite(e) || !std::isfinite(s))
      throw std::invalid_argument("XVV site unit conversion overflow");
    data.sites.push_back(
        {names->second.fields[site], q, density[site], 1.5, s, e});
  }
  std::size_t first = 0;
  for (auto count : data.sites_per_species) {
    const double molecular_density =
        density[first] / static_cast<double>(data.multiplicities[first]);
    double molecular_charge = 0.0, absolute_charge = 0.0;
    for (std::size_t site = first; site < first + count; ++site) {
      const double site_density =
          density[site] / static_cast<double>(data.multiplicities[site]);
      if (!std::isfinite(site_density) || site_density <= 0.0 ||
          std::abs(site_density - molecular_density) >
              1e-7 * std::max(site_density, molecular_density))
        throw std::invalid_argument(
            "inconsistent XVV site densities within a species");
      const double q = data.sites[site].charge *
                       static_cast<double>(data.multiplicities[site]);
      molecular_charge += q;
      absolute_charge += std::abs(q);
    }
    if (!std::isfinite(molecular_charge) || !std::isfinite(absolute_charge))
      throw std::invalid_argument("non-finite XVV species charge");
    first += count;
  }
  auto &response = data.susceptibility;
  response.sample_count = samples;
  response.wave_number_spacing =
      (std::numbers::pi / static_cast<double>(samples)) /
      data.radial_grid_spacing;
  // Fortran xvv(k,source,target) is already contiguous [target][source][k].
  response.values = real_values(sections, "XVV", sites * sites * samples);
  if (!std::isfinite(response.wave_number_spacing) ||
      response.wave_number_spacing <= 0.0)
    throw std::invalid_argument("XVV wave number spacing is not representable");
  for (std::size_t target = 0; target < sites; ++target)
    for (std::size_t source = 0; source < target; ++source) {
      double pair_peak = 1e-14;
      for (std::size_t k = 0; k < samples; ++k) {
        const double left = density[target] *
            response.values[(target * sites + source) * samples + k];
        const double right = density[source] *
            response.values[(source * sites + target) * samples + k];
        if (!std::isfinite(left) || !std::isfinite(right))
          throw std::invalid_argument("XVV reciprocity weighting overflow");
        pair_peak = std::max({pair_peak, std::abs(left), std::abs(right)});
      }
      for (std::size_t k = 0; k < samples; ++k) {
        double &a = response.values[(target * sites + source) * samples + k];
        double &b = response.values[(source * sites + target) * samples + k];
        const double left = density[target] * a, right = density[source] * b;
        const double difference = std::abs(left - right);
        // Amber's equivalent-site intramolecular reduction can retain tiny
        // geometry roundoff. A pair-peak absolute term bounds this error at
        // spectral zeros, where a sample-relative criterion is ill-conditioned.
        // Amber's equivalent-site reduction can leave a small, systematic
        // density-weighted mismatch in SPC-style XVV tables (larger than the
        // binary roundoff seen in TIP3P). Keep the import gate bounded by the
        // pair peak while allowing the documented 1e-6-scale reduction error;
        // the accepted pair is projected to exact reciprocity immediately
        // below, so the OZ solver still receives a symmetric response.
        const double tolerance = 1e-7 * pair_peak +
            5e-7 * std::max({1e-14, std::abs(left), std::abs(right)});
        if (!std::isfinite(difference) || difference > tolerance)
          throw std::invalid_argument(
              "XVV response violates density-weighted reciprocity");
        data.reciprocity_max_absolute_error =
            std::max(data.reciprocity_max_absolute_error, difference);
        data.reciprocity_max_relative_correction = std::max(
            data.reciprocity_max_relative_correction,
            (0.5 * difference) / pair_peak);
        // Project only the bounded import error. The core OZ reciprocity
        // contract remains strict for this table and all other response inputs.
        const double shared = 0.5 * left + 0.5 * right;
        a = shared / density[target];
        b = shared / density[source];
        if (!std::isfinite(a) || !std::isfinite(b))
          throw std::invalid_argument("XVV reciprocity conversion overflow");
      }
    }
  data.background_correction =
      optional_real_values(sections, "BACKGROUND_CORRECTION", sites);
  data.delhv0 = optional_real_values(sections, "DELHV0", sites);
  data.delhv0_dt = optional_real_values(sections, "DELHV0_DT", sites);
  return data;
}

void apply_amber_xvv(SolventParameters &solvent, const AmberXvvData &data) {
  // Copy before mutation, so an allocation failure preserves the old solvent.
  auto sites = data.sites;
  auto response = data.susceptibility;
  auto species_charges = data.species_charges;
  auto background_correction = data.background_correction;
  auto delhv0 = data.delhv0;
  auto delhv0_dt = data.delhv0_dt;
  solvent.rism_sites = std::move(sites);
  solvent.rism_radial_susceptibility = std::move(response);
  solvent.temperature = data.temperature;
  solvent.dielectric = data.dielectric;
  solvent.rism_inverse_debye_length = data.inverse_debye_length;
  solvent.rism_compressibility = data.compressibility;
  solvent.rism_charge_smearing = data.charge_smearing;
  solvent.rism_background_correction = std::move(background_correction);
  solvent.rism_delhv0 = std::move(delhv0);
  solvent.rism_delhv0_dt = std::move(delhv0_dt);
  solvent.rism_species_charges = std::move(species_charges);
  solvent.rism_bulk_susceptibility.clear();
  solvent.rism_direct_correlation.clear();
  solvent.rism_convolution_kernel.clear();
  solvent.rism_site_convolution_kernels.clear();
}
} // namespace libsolvent
