#pragma once

#include <libsolvent/types.hpp>
#include <string>

namespace SolventKernals {
using libsolvent::Atom;
using libsolvent::DerivativeLevel;
using libsolvent::ModelKind;
using libsolvent::Molecule;
using libsolvent::SolvationRequest;
using libsolvent::SolvationResult;

// One serial CPU calculation, with or without an initialized Kokkos runtime.
// The source, cavity, model and derivative settings are kept unchanged.
SolvationResult evaluate_cpu(const SolvationRequest& request);

// Continuum calculation with atomic charges (e), positions and radii (angstrom).
// For explicit sources, custom solvents or 3D-RISM bulk data, use evaluate_cpu.
SolvationResult solvate_cpu(const Molecule& molecule,
                            const std::string& solvent = "water",
                            ModelKind model = ModelKind::IEFPCM,
                            DerivativeLevel derivatives = DerivativeLevel::Energy);
} // namespace SolventKernals
