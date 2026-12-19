#include "SolventKernals/OzPressure.hpp"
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
    // A neutral single-species rism1d run can leave roundoff in both
    // QSPV and inverse Debye length. Canonicalize only when the independent
    // site-charge sum is also neutral. Never change a mixture or ion.
    const double noise = 32 * std::numeric_limits<double>::epsilon();
    if (species == 1 && std::abs(molecular_charge) <= noise * absolute_charge &&
        data.inverse_debye_length <= noise &&
        std::all_of(data.species_charges.begin(), data.species_charges.end(),
                    [noise](double q) { return std::abs(q) <= noise; })) {
      data.inverse_debye_length = 0.;
      std::fill(data.species_charges.begin(), data.species_charges.end(), 0.);
    }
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

OzPressureResult oz_pressure(const AmberXvvData &bulk, double energy,
                             double direct_moment) {
  const auto n = bulk.sites.size();
  const double k = bulk.compressibility;
  const double thermal = boltzmann_ev * bulk.temperature;
  if (!n || bulk.sites_per_species.size() != 1 ||
      bulk.sites_per_species[0] != n || bulk.multiplicities.size() != n ||
      bulk.species_charges.size() != n || bulk.inverse_debye_length != 0.)
    throw std::invalid_argument("PC+ requires a single molecular XVV species");
  if (!(std::isfinite(k) && k > 0. && std::isfinite(thermal) && thermal > 0. &&
        std::isfinite(energy) && std::isfinite(direct_moment)))
    throw std::invalid_argument("Invalid PC+ state, energy or direct moment");
  double rho = 0., count = 0., charge = 0.;
  for (std::size_t i = 0; i < n; ++i) {
    const auto mult = bulk.multiplicities[i];
    if (!mult || bulk.species_charges[i] != 0.)
      throw std::invalid_argument("Expected neutral XVV with positive multiplicities");
    const double density = bulk.sites[i].bulk_density / mult;
    if (!i) rho = density;
    if (!(density > 0. && std::isfinite(density) &&
          std::abs(density - rho) <= 1.e-7 * rho))
      throw std::invalid_argument("Inconsistent XVV molecular number densities");
    count += mult;
    charge += mult * bulk.sites[i].charge;
  }
  if (!(std::abs(charge) <= 1.e-6))
    throw std::invalid_argument("Expected neutral molecular site charges");

  const double p = .5 * thermal * (1. / k + (count - 2.) * rho);
  const double partial = k * (1. - direct_moment);
  // Compute directly, not by subtracting two nearly equal volumes at weak coupling.
  const double excess = -k * direct_moment;
  const double standard = energy - p * partial;
  const double insertion = energy - p * excess;
  if (!std::isfinite(p) || !std::isfinite(standard) || !std::isfinite(insertion))
    throw std::overflow_error("PC+ pressure correction overflow");
  return {p, partial, excess, standard, insertion};
}

double oz_cubic_volume(const AmberXvvData &bulk, const SolvationResult &result,
                       double grid_spacing) {
  const auto &h = result.rism_total_correlation;
  const auto n = bulk.sites.size();
  if (!result.converged || !n || h.empty() || h.size() % n ||
      !(grid_spacing > 0. && std::isfinite(grid_spacing)))
    throw std::invalid_argument("Need complete converged KH fields and positive spacing");
  double density = 0.;
  for (const auto &s : bulk.sites) {
    if (!(s.bulk_density > 0. && std::isfinite(s.bulk_density)))
      throw std::invalid_argument("Invalid depletion site density");
    density += s.bulk_density;
  }
  const auto cells = h.size() / n;
  double sum = 0.;
  for (std::size_t i = 0; i < cells; ++i) {
    double deficit = 0.;
    for (std::size_t s = 0; s < n; ++s)
      deficit -= bulk.sites[s].bulk_density * h[s * cells + i];
    deficit /= density;
    sum += deficit * deficit * deficit;
  }
  const double volume = sum * std::pow(grid_spacing, 3);
  if (!std::isfinite(volume))
    throw std::overflow_error("Nonfinite cubic depletion");
  return volume;
}

double oz_collective_insertion(const AmberXvvData &bulk, double energy,
                               double direct_moment, double cubic_volume) {
  return OzInsertionReference(bulk, direct_moment, cubic_volume)
      .evaluate(energy, direct_moment);
}

OzInsertionReference::OzInsertionReference(const AmberXvvData &bulk,
                                           double direct_moment,
                                           double cubic_volume)
    : moment_(direct_moment) {
  const auto state = oz_pressure(bulk, 0., direct_moment);
  if (!std::isfinite(cubic_volume))
    throw std::invalid_argument("Need finite cubic depletion volume");
  const double rho = bulk.sites[0].bulk_density / bulk.multiplicities[0];
  const double molecular = .5 * boltzmann_ev * bulk.temperature *
                           (1. / bulk.compressibility - rho);
  const double site = state.excess_pressure - molecular;
  const double v = std::max(0., state.excess_volume);
  // Poisson expectation of N * 1[N>=2] divided by molecular number density.
  const double collective = -v * std::expm1(-rho * v);
  pressure_k_ = state.excess_pressure * bulk.compressibility;
  molecular_ = molecular * collective;
  site_ = site * cubic_volume;
  if (!std::isfinite(pressure_k_) || !std::isfinite(molecular_) || !std::isfinite(site_))
    throw std::overflow_error("Insertion reference overflow");
}

OzInsertionReference OzInsertionReference::tagged(
    const AmberXvvData &bulk, double uncharged_moment, double uncharged_cubic_volume,
    double tagged_moment, double tagged_uncharged_cubic_volume) {
  const auto tag = oz_pressure(bulk, 0., tagged_moment);
  const double rho = bulk.sites[0].bulk_density / bulk.multiplicities[0];
  const double ratio = rho * tag.partial_volume;
  if (!(std::isfinite(ratio) && ratio > 0. &&
        std::isfinite(tagged_uncharged_cubic_volume) && tagged_uncharged_cubic_volume > 0.))
    throw std::invalid_argument("Expected positive finite tagged solvent volumes");
  // The exact tagged partial volume is 1/rho. Applying that scale to the
  // incremental cubic volume is an approximation, not a change to bulk K.
  double volume = uncharged_cubic_volume;
  if (volume > tagged_uncharged_cubic_volume)
    volume = tagged_uncharged_cubic_volume + (volume - tagged_uncharged_cubic_volume) / ratio;
  return OzInsertionReference(bulk, uncharged_moment, volume);
}

double OzInsertionReference::evaluate(double energy, double direct_moment) const {
  if (!std::isfinite(energy) || !std::isfinite(direct_moment))
    throw std::invalid_argument("Need finite KH energy and direct moment");
  // S(L) + Z(Q) - Z(L): the raw uncharged energy cancels exactly.
  const double work = energy + packing_shift_ - molecular_ - site_ + pressure_k_ * (direct_moment - moment_);
  if (!std::isfinite(work))
    throw std::overflow_error("Collective insertion overflow");
  return work;
}

OzInsertionReference OzPackingCycle::reference(const AmberXvvData &bulk,
                                                double tagged_moment,
                                                double tagged_entropy_volume) const {
  // The tag rescales the incremental site volume, not the charging work.
  auto ref = OzInsertionReference::tagged(bulk, packing.direct_moment,
      packing.entropy_volume, tagged_moment, tagged_entropy_volume);
  ref.packing_shift_ = packing.energy - uncharged.energy;
  ref.moment_ = uncharged.direct_moment;
  return ref;
}

double OzPackingCycle::evaluate(const AmberXvvData &bulk, double tagged_moment,
                                double tagged_entropy_volume) const {
  return reference(bulk, tagged_moment, tagged_entropy_volume)
      .evaluate(charged.energy, charged.direct_moment);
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
