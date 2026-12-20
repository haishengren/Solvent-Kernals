#pragma once
#include <SolventKernals/OzPressure.hpp>

namespace libsolvent::detail {
// Private response data. Densities are rho_s * g_s evaluated by the closure,
// not 1+h from the last iteration; the distinction matters in depleted cells.
struct OzResponseFields {
  OzPackingCycle cycle{};
  std::vector<double> charged, uncharged, packing;
  std::vector<double> resolvent; // (chi + shift I)^-1, [to,from,z,y,x_half]
};

OzResponseFields oz_response_fields(const SolvationRequest &q, const AmberXvvData &bulk,
                                    const std::vector<std::size_t> &wca_sites,
                                    bool cycle, double shift, bool fp32_history);
} // namespace libsolvent::detail
