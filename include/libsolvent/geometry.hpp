#pragma once
#include "types.hpp"
#include <vector>

namespace libsolvent {
struct SurfacePoint { Vec3 position; Vec3 normal; double area{0.0}; std::size_t atom_index{0}; };
std::vector<SurfacePoint> fibonacci_surface(const Molecule& molecule, std::size_t points_per_atom, double probe_radius);
// Model-aware electrostatic surface. Intrinsic parameterized SMD selects its
// Coulomb table with no probe; other cases select the supplied radii and probe.
std::vector<SurfacePoint> density_cavity_surface(const SolvationRequest& request);
// Angstrom. Intrinsic Coulomb radii use the SMD 2009 optimized values (Br=3.06)
// and the NWChem Mantina extension for other elements through Z=102. Higher
// elements use the documented 2.0 A fallback; Z=0 is not an atomic SMD radius.
double smd_intrinsic_coulomb_radius(int atomic_number, double hbond_acidity);
double smd_vdw_radius(int atomic_number);
// CDS radius plus solvent.smd_probe_radius. Kept separate from the SMD
// electrostatic cavity, which adds no PCM probe in Intrinsic mode.
std::vector<SurfacePoint> smd_cds_surface(const SolvationRequest& request);
}
