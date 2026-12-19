#pragma once
#include "SolventKernals/OzTwoGrid.hpp"

namespace libsolvent::detail {
// Optional per-atom exterior energies, eV, in request order.
OzTailCorrection lj_tail(const SolvationRequest &q,
                         const std::vector<std::size_t> &wca_sites,
                         std::vector<double> *atomic);
} // namespace libsolvent::detail
