#pragma once
#include <cstddef>
#include <libsolvent/types.hpp>
#include <memory>
#include <vector>

namespace SolventKernals::research {
// Thermodynamic variational bounds on the discrete KH free energy (eV).
struct ChargingWindow {
  double lower_eV, upper_eV;
};
struct ChargingRelaxation {
  double forward_eV, reverse_eV; // solvent frozen at the initial endpoint
  // Signed contributions to forward minus reverse, in solvent site order.
  std::vector<double> asymmetry_by_site_eV;
};

// q(t) = q(0) + t*dq, 0 <= t <= 1. Fixed geometry, site parameters and grid.
// Only a neutral redistribution, KH, radial positive response, no long-range
// split.
class KhChargingPath {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  KhChargingPath(const libsolvent::SolvationRequest &,
                 const std::vector<double> &dq);
  ~KhChargingPath();
  KhChargingPath(KhChargingPath &&) noexcept;
  KhChargingPath &operator=(KhChargingPath &&) noexcept;
  ChargingWindow window(double t) const; // no OZ iterations or FFTs
  void add_anchor(double t); // one nonlinear solve at a new charge state
  std::size_t anchor_count() const;
  // Throws when the endpoint density change is smaller than the achieved
  // closure resolution. A zero external-potential change returns zero work.
  ChargingRelaxation relaxation() const;
};
} // namespace SolventKernals::research
