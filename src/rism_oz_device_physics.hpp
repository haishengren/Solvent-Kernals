#pragma once

#include "rism_oz_internal.hpp"
#include "rism_oz_energy.hpp"
#include "rism_long_range.hpp"
#include "reaction_potential.hpp"
#ifdef LIBSOLVENT_HAS_KOKKOS
#include <Kokkos_Core.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace libsolvent::detail {

inline std::size_t checked_oz_product(std::size_t left, std::size_t right,
                                      const char *message) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right)
    throw std::length_error(message);
  return left * right;
}

inline std::size_t checked_oz_slab_cells(std::size_t z_begin,
                                         std::size_t z_extent,
                                         std::size_t n) {
  if (z_begin > n || z_extent == 0 || z_extent > n - z_begin)
    throw std::invalid_argument("OZ device slab is outside the domain");
  const std::size_t plane = checked_oz_product(
      n, n, "OZ device grid plane exceeds the addressable range");
  return checked_oz_product(
      z_extent, plane, "OZ device slab exceeds the addressable range");
}

inline std::size_t checked_oz_slab_begin(std::size_t z_begin,
                                         std::size_t n) {
  const std::size_t plane = checked_oz_product(
      n, n, "OZ device grid plane exceeds the addressable range");
  return checked_oz_product(
      z_begin, plane, "OZ device slab offset exceeds the addressable range");
}

struct OzForce {
  double x, y, z;
  KOKKOS_INLINE_FUNCTION OzForce &operator+=(const OzForce &other) {
    x += other.x;
    y += other.y;
    z += other.z;
    return *this;
  }
};
} // namespace libsolvent::detail

namespace Kokkos {
template <> struct reduction_identity<libsolvent::detail::OzForce> {
  KOKKOS_FORCEINLINE_FUNCTION static libsolvent::detail::OzForce sum() {
    return {0.0, 0.0, 0.0};
  }
};
} // namespace Kokkos

namespace libsolvent::detail {

// A request-local cache: only POD atom/source/site data crosses the device
// boundary. Its potential and final density stay in the FFT execution space.
class OzDevicePhysics {
  using Exec = Kokkos::DefaultExecutionSpace;
  using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
  using Teams = Kokkos::TeamPolicy<Exec, Kokkos::IndexType<std::size_t>>;
  using Team = typename Teams::member_type;
public:
  // nvcc must be able to name the value types of views captured by device kernels.
  struct Source {
    double x, y, z, charge;
  };
  struct AtomData {
    double x, y, z, force_charge, sigma, sqrt_epsilon;
  };
  struct SiteData {
    double charge, density, sigma, sqrt_epsilon, k0_charge_derivative;
    bool wca = false;
  };
private:
  Exec execution_;
  std::size_t n_, cells_, begin_, site_count_, atom_count_, source_count_;
  double spacing_, center_, floor_, volume_, thermal_, density_tolerance_;
  Vec3 grid_center_;
  bool hnc_, gradients_, stationary_;
  Kokkos::View<Source *> sources_;
  Kokkos::View<AtomData *> atoms_;
  Kokkos::View<SiteData *> sites_;
  Kokkos::View<double *> potential_;

public:
  using Field = Kokkos::View<double *>;
  OzDevicePhysics(const SolvationRequest &request, std::size_t z_begin,
                  std::size_t z_extent, Exec execution = Exec{})
      : execution_(execution),
        n_(std::max<std::size_t>(request.grid_points, 4)),
        cells_(checked_oz_slab_cells(z_begin, z_extent, n_)),
        begin_(checked_oz_slab_begin(z_begin, n_)),
        site_count_(request.solvent.rism_sites.size()),
        atom_count_(request.molecule.atoms.size()),
        source_count_(electrostatic_source_count(request)),
        spacing_(request.grid_spacing),
        center_(0.5 * static_cast<double>(n_ - 1) * spacing_),
        floor_(request.rism_minimum_distance), volume_(std::pow(spacing_, 3)),
        thermal_(8.617333262145e-5 * request.solvent.temperature),
        density_tolerance_(
            std::max(request.convergence_threshold,
                     64.0 * std::numeric_limits<double>::epsilon())),
        grid_center_(request.rism_grid_center),
        hnc_(request.rism_closure == RismClosure::HNC),
        gradients_(request.derivatives != DerivativeLevel::Energy),
        stationary_(request.rism_iteration.stationary_energy),
        sources_("oz_sources", source_count_), atoms_("oz_atoms", atom_count_),
        sites_("oz_sites", site_count_),
        potential_("oz_potential",
                   checked_oz_product(site_count_, cells_,
                                      "OZ device potential exceeds the addressable range")) {
    auto sites = Kokkos::create_mirror_view(sites_);
    const auto k0_derivative = make_oz_xvv_k0_charge_derivative(request, n_);
    for (std::size_t i = 0; i < site_count_; ++i) {
      const auto &site = request.solvent.rism_sites[i];
      sites(i) = {site.charge, site.bulk_density, site.lj_sigma,
                  std::sqrt(site.lj_epsilon),
                  k0_derivative.empty() ? 0.0 : k0_derivative[i]};
    }
    Kokkos::deep_copy(execution_, sites_, sites);
    // The host mirrors may alias HostSpace or own staging allocations.
    execution_.fence("OZ site upload complete");
    update_geometry(request);
  }

  void set_wca_sites(const std::vector<std::size_t> &indices) {
    if (indices.empty()) return;
    auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sites_);
    for (auto i : indices) {
      if (i >= site_count_) throw std::invalid_argument("WCA site index out of range");
      host(i).wca = true;
    }
    Kokkos::deep_copy(execution_, sites_, host);
    execution_.fence("WCA site upload complete");
  }

  const Field &potential() const { return potential_; }

  // Hessian displacements reuse the same site data and potential allocation.
  // The private workspace guarantees unchanged solvent/grid controls.
  void update_geometry(const SolvationRequest &request) {
    if (request.molecule.atoms.size() != atom_count_ ||
        electrostatic_source_count(request) != source_count_ ||
        request.rism_grid_center.x != grid_center_.x ||
        request.rism_grid_center.y != grid_center_.y ||
        request.rism_grid_center.z != grid_center_.z)
      throw std::invalid_argument("OZ workspace geometry dimensions changed");
    gradients_ = request.derivatives != DerivativeLevel::Energy;
    auto sources = Kokkos::create_mirror_view(sources_);
    std::size_t source = 0;
    for_each_electrostatic_source(
        request, [&](const Vec3 &position, double charge) {
          sources(source++) = {position.x, position.y, position.z, charge};
        });
    auto atoms = Kokkos::create_mirror_view(atoms_);
    for (std::size_t i = 0; i < atom_count_; ++i) {
      const auto &atom = request.molecule.atoms[i];
      const double force_charge = !request.electrostatic_sources.empty() ? 0.0
                                  : !request.electron_density.empty()
                                      ? static_cast<double>(atom.atomic_number)
                                      : atom.charge;
      atoms(i) = {atom.position.x,    atom.position.y,
                  atom.position.z,    force_charge,
                  atom.rism_lj_sigma, std::sqrt(atom.rism_lj_epsilon)};
    }
    Kokkos::deep_copy(execution_, sources_, sources);
    Kokkos::deep_copy(execution_, atoms_, atoms);
    execution_.fence("OZ geometry upload complete");
  }

  const auto &sources() const { return sources_; }
  const auto &sites() const { return sites_; }

  template <bool RepulsiveOnly = false>
  void construct_potential(const Field &bare = {}, const Field &external = {}) {
    const auto sources = sources_;
    const auto atoms = atoms_;
    const auto sites = sites_;
    const auto potential = potential_;
    const std::size_t n = n_, cells = cells_, begin = begin_,
                      source_count = (RepulsiveOnly || external.size()) ? 0 : source_count_, atom_count = atom_count_,
                      site_count = site_count_;
    const double spacing = spacing_, center = center_, floor = floor_;
    const auto grid_center = grid_center_;
    int invalid = 0;
    // One work item per cell: the electrostatic source sum is reused for all
    // solvent sites; adjacent work items write adjacent entries of each site.
    Kokkos::parallel_reduce(
        "oz_device_potential", Policy(execution_, 0, cells),
        KOKKOS_LAMBDA(std::size_t k, int &bad) {
          const std::size_t global = begin + k;
          const double x = static_cast<double>(global % n) * spacing - center + grid_center.x,
                       y = static_cast<double>((global / n) % n) * spacing -
                           center + grid_center.y,
                       z = static_cast<double>(global / (n * n)) * spacing -
                           center + grid_center.z;
          double electrostatic = external.size() ? external(k) : 0.0;
          for (std::size_t i = 0; i < source_count; ++i) {
            const auto source = sources(i);
            const double radius = Kokkos::fmax(
                floor, Kokkos::hypot(Kokkos::hypot(x - source.x, y - source.y),
                                     z - source.z));
            electrostatic += 14.3996454784255 * source.charge / radius;
          }
          if (bare.size()) bare(k) = electrostatic;
          int cell_invalid = 0;
          for (std::size_t s = 0; s < site_count; ++s) {
            const auto site = sites(s);
            double value = site.charge * electrostatic;
            for (std::size_t i = 0; i < atom_count; ++i) {
              const auto atom = atoms(i);
              if (atom.sqrt_epsilon == 0.0 || site.sqrt_epsilon == 0.0)
                continue;
              const double radius = Kokkos::fmax(
                  floor, Kokkos::hypot(Kokkos::hypot(x - atom.x, y - atom.y),
                                       z - atom.z));
              const double ratio =
                               (0.5 * atom.sigma + 0.5 * site.sigma) / radius,
                           square = ratio * ratio,
                           sixth = square * square * square;
              const double epsilon = atom.sqrt_epsilon * site.sqrt_epsilon;
              if (RepulsiveOnly || site.wca) {
                // WCA at the pair minimum: LJ + epsilon inside, zero outside.
                const double core = Kokkos::fmax(sixth - 0.5, 0.0);
                value += 4.0 * epsilon * core * core;
              } else {
                value += 4.0 * epsilon * sixth * (sixth - 1.0);
              }
            }
            potential(s * cells + k) = value;
            if (!Kokkos::isfinite(value))
              cell_invalid = 1;
          }
          if (cell_invalid > bad)
            bad = cell_invalid;
        },
        Kokkos::Max<int>(invalid));
    execution_.fence("OZ device potential complete");
    if (invalid)
      throw std::runtime_error("OZ device interaction potential overflow");
  }

  void finish(const Field &c, const Field &h, const Field &xvv_k0,
              OzCorrelations &result, bool export_fields = true, bool pse2 = false) {
    const auto sites = sites_;
    // The iteration has finished: each work item reads its physical u before
    // reusing that entry for density, avoiding another site-major grid array.
    const auto density = potential_;
    const std::size_t cells = cells_, size = cells_ * site_count_;
    const double thermal = thermal_, volume = volume_,
                 tolerance = density_tolerance_;
    const bool hnc = hnc_, stationary = stationary_;
    const bool has_k0 = xvv_k0.extent(0) != 0;
    const auto k0_values = xvv_k0;
    int invalid = 0;
    double energy = 0.0;
    double k0_reaction_shift = 0.0;
    Kokkos::parallel_reduce(
        "oz_device_thermodynamics", Policy(execution_, 0, size),
        KOKKOS_LAMBDA(std::size_t i, double &sum, double &shift, int &bad) {
          const double total = h(i), direct = c(i),
                       bulk = sites(i / cells).density;
          const double k0 = has_k0 ? k0_values(i / cells) : 0.0;
          // c has already been restored to the complete direct correlation;
          // h already includes the k=0 correction. Directly evaluate the
          // closure's g to avoid residual leakage at repulsive grid points.
          const double argument = -density(i) / thermal + (total - direct);
          const double g = hnc || argument < 0.0 ? Kokkos::exp(argument)
                                                 : 1.0 + argument + (pse2 ? 0.5 * argument * argument : 0.0);
          const double rho = bulk * g;
          // Amber's HNC/KH functional uses hk0=1+huvk0/2 for the
          // direct-correlation term when an XVV k=0 correction is active.
          // The correction is uniform in real space, so this is the
          // corresponding -huvk0*c/2 contribution per grid cell.
          const double term = thermal * bulk * volume *
                              oz_energy_integrand(total, direct, k0, argument,
                                                  g, hnc, stationary, pse2);
          const double k0_derivative = sites(i / cells).k0_charge_derivative;
          const double charge_term =
              k0_derivative == 0.0
                  ? 0.0
                  : -thermal * bulk * volume * direct * k0_derivative;
          const bool valid = Kokkos::isfinite(total) &&
                             Kokkos::isfinite(direct) &&
                             total >= -1.0 - tolerance &&
                             Kokkos::isfinite(rho) && Kokkos::isfinite(term) &&
                             Kokkos::isfinite(charge_term);
          density(i) = rho;
          if (valid) {
            sum += term;
            shift += charge_term;
          }
          const int flag = valid ? 0 : 1;
          if (flag > bad)
            bad = flag;
        },
        Kokkos::Sum<double>(energy), Kokkos::Sum<double>(k0_reaction_shift),
        Kokkos::Max<int>(invalid));
    execution_.fence("OZ device thermodynamics complete");
    if (invalid || !std::isfinite(energy) || !std::isfinite(k0_reaction_shift))
      throw std::runtime_error("OZ device solution has invalid correlations, "
                               "density or free energy");
    result.local_energy = energy;
    result.local_k0_reaction_shift = k0_reaction_shift;
    if (gradients_)
      result.local_gradient = gradient(density);
    if (export_fields) {
      auto host =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), density);
      result.density.resize(size);
      for (std::size_t i = 0; i < size; ++i)
        result.density[i] = host(i);
    }
    result.device_physics = true;
  }

  // Called after every rank has completed finish() successfully. The u buffer
  // now contains site densities. Collapse them on device to one charge/cell;
  // the sampling kernel uploads only query coordinates, not a full grid.
  Field cell_charges(bool distributed) const {
    Field charges;
    bool valid = true;
    const auto density = potential_;
    const auto sites = sites_;
    const std::size_t cells = cells_, site_count = site_count_;
    const double volume = volume_;
    try {
      charges = Field("oz_reaction_cell_charge", cells);
      int invalid = 0;
      Kokkos::parallel_reduce("oz_reaction_collapse_sites", Policy(execution_, 0, cells),
          KOKKOS_LAMBDA(std::size_t k, int &bad) {
            double charge = 0.0;
            for (std::size_t s = 0; s < site_count; ++s)
              charge += sites(s).charge * density(s*cells+k);
            charges(k) = volume * charge;
            // A valid cell must replace the Max<int> reduction identity.
            const int flag = Kokkos::isfinite(charges(k)) ? 0 : 1;
            if (flag > bad) bad = flag;
          }, Kokkos::Max<int>(invalid));
      execution_.fence("OZ reaction charge preparation complete");
      valid = invalid == 0;
    } catch (const std::exception &) { valid = false; }
    reaction_collective_status(valid, distributed,
        "OZ reaction charge preparation failed on a rank");
    return charges;
  }

  std::vector<double> reaction_potential(const SolvationRequest &request,
                                         bool distributed) const {
    if (request.reaction_potential_points.empty()) return {};
    const auto charges = cell_charges(distributed);
    const std::size_t cells = cells_, n = n_, begin = begin_;
    const double spacing = spacing_, center = center_;
    const auto grid_center = grid_center_;
    return sample_device_reaction_potential(request.reaction_potential_points, cells,
        KOKKOS_LAMBDA(std::size_t k) {
          const std::size_t global = begin+k;
          return ReactionCharge{static_cast<double>(global%n)*spacing-center+grid_center.x,
              static_cast<double>((global/n)%n)*spacing-center+grid_center.y,
              static_cast<double>(global/(n*n))*spacing-center+grid_center.z, charges(k)};
        }, floor_, distributed, execution_);
  }

  std::vector<Vec3> gradient(const Field &density) const {
    std::vector<Vec3> result(atom_count_);
    if (atom_count_ == 0)
      return result;
    // Split each atom across several teams, even for a one-atom solute. Limit
    // workspace to 256 partial vectors per atom; no floating-point atomics.
    const std::size_t tiles =
        std::min<std::size_t>(256, cells_ / 4096 + (cells_ % 4096 != 0));
    const std::size_t chunk = cells_ / tiles + (cells_ % tiles != 0);
    if (atom_count_ >
        static_cast<std::size_t>(std::numeric_limits<int>::max()) / tiles)
      throw std::length_error("OZ device gradient team count overflow");
    Kokkos::View<OzForce *> partial("oz_force_partial", atom_count_ * tiles),
        gradient("oz_force", atom_count_);
    const auto atoms = atoms_;
    const auto sites = sites_;
    const std::size_t n = n_, cells = cells_, begin = begin_,
                      site_count = site_count_;
    const double spacing = spacing_, center = center_, floor = floor_,
                 volume = volume_;
    const auto grid_center = grid_center_;
    Kokkos::parallel_for(
        "oz_device_force_tiles",
        Teams(execution_, atom_count_ * tiles, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Team &team) {
          const std::size_t block = team.league_rank(),
                            atom_index = block / tiles,
                            first = (block % tiles) * chunk,
                            last = Kokkos::min(cells, first + chunk);
          const auto atom = atoms(atom_index);
          OzForce sum{0.0, 0.0, 0.0};
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, first, last),
              [&](const std::size_t k, OzForce &local) {
                const std::size_t global = begin + k;
                const double dx = static_cast<double>(global % n) * spacing -
                                  center + grid_center.x - atom.x,
                             dy = static_cast<double>((global / n) % n) *
                                      spacing -
                                  center + grid_center.y - atom.y,
                             dz = static_cast<double>(global / (n * n)) *
                                      spacing -
                                  center + grid_center.z - atom.z;
                const double radius = Kokkos::hypot(Kokkos::hypot(dx, dy), dz);
                if (radius <= floor)
                  return;
                for (std::size_t s = 0; s < site_count; ++s) {
                  const auto site = sites(s);
                  double derivative = 14.3996454784255 * atom.force_charge *
                                      site.charge / (radius * radius * radius);
                  if (atom.sqrt_epsilon > 0.0 && site.sqrt_epsilon > 0.0) {
                    const double ratio = (0.5 * atom.sigma + 0.5 * site.sigma) /
                                         radius,
                                 square = ratio * ratio,
                                 sixth = square * square * square;
                    derivative +=
                        24.0 * (atom.sqrt_epsilon * site.sqrt_epsilon) * sixth *
                        (2.0 * sixth - 1.0) / (radius * radius);
                  }
                  const double weight =
                      density(s * cells + k) * volume * derivative;
                  local.x += dx * weight;
                  local.y += dy * weight;
                  local.z += dz * weight;
                }
              },
              Kokkos::Sum<OzForce>(sum));
          Kokkos::single(Kokkos::PerTeam(team), [&] { partial(block) = sum; });
        });
    Kokkos::parallel_for(
        "oz_device_force_atoms", Teams(execution_, atom_count_, Kokkos::AUTO),
        KOKKOS_LAMBDA(const Team &team) {
          const std::size_t atom = team.league_rank();
          OzForce sum{0.0, 0.0, 0.0};
          Kokkos::parallel_reduce(
              Kokkos::TeamThreadRange(team, std::size_t{0}, tiles),
              [&](const std::size_t tile, OzForce &local) {
                local += partial(atom * tiles + tile);
              },
              Kokkos::Sum<OzForce>(sum));
          Kokkos::single(Kokkos::PerTeam(team), [&] { gradient(atom) = sum; });
        });
    execution_.fence("OZ device force complete");
    auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), gradient);
    for (std::size_t i = 0; i < atom_count_; ++i) {
      const auto value = host(i);
      if (!std::isfinite(value.x) || !std::isfinite(value.y) ||
          !std::isfinite(value.z))
        throw std::runtime_error("OZ device solvation gradient overflow");
      result[i] = {value.x, value.y, value.z};
    }
    return result;
  }
};
} // namespace libsolvent::detail
#endif
