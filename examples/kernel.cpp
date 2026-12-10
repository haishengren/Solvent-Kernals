#include <SolventKernals/SolventKernals.hpp>
#include <Kokkos_Core.hpp>
#include <iostream>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);  // owned by the host application
  SolventKernals::SolvationRequest water;
  water.molecule.atoms = {{8, -0.834, 1.52, {0.0, 0.0, 0.0}},
                          {1,  0.417, 1.20, {0.7572, 0.5860, 0.0}},
                          {1,  0.417, 1.20, {-0.7572, 0.5860, 0.0}}};
  water.solvent = SolventKernals::solvent_parameters("water");
  water.derivatives = SolventKernals::DerivativeLevel::Gradient;
  const auto result = SolventKernals::evaluate(water);
  std::cout << "IEFPCM polarization energy (eV): " << result.energy << '\n';
  return result.converged ? 0 : 1;
}
