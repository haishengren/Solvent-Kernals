#pragma once
#include <SolventKernals/OzField.hpp>
#include <SolventKernals/OzPressure.hpp>
#include <SolventKernals/OzPair.hpp>
#include <SolventKernals/OzTwoGrid.hpp>
#include <SolventKernals/Cpu.hpp>
#include <SolventKernals/HessianWork.hpp>
#include <libsolvent/rism_io.hpp>
#include <libsolvent/solvent.hpp>
#include <libsolvent/smd_cds.hpp>

namespace SolventKernals {
using libsolvent::Accelerator;
using libsolvent::AmberXvvData;
using libsolvent::Atom;
using libsolvent::Bond;
using libsolvent::ChargeSource;
using libsolvent::ContinuumCavity;
using libsolvent::ContinuumIterationOptions;
using libsolvent::ContinuumSolver;
using libsolvent::DerivativeLevel;
using libsolvent::ElectronDensityPoint;
using libsolvent::HessianSource;
using libsolvent::ModelKind;
using libsolvent::Molecule;
using libsolvent::ParallelBackend;
using libsolvent::ParallelCapabilities;
using libsolvent::ParallelOptions;
using libsolvent::RismAcceleration;
using libsolvent::RismHessianSeed;
using libsolvent::RismClosure;
using libsolvent::RismEquation;
using libsolvent::RismIterationOptions;
using libsolvent::RismLongRangePath;
using libsolvent::RismLongRangeTreatment;
using libsolvent::RismRadialSusceptibility;
using libsolvent::RismSite;
using libsolvent::SmdCdsPlan;
using libsolvent::SmdCdsTerms;
using libsolvent::SmdRadiiMode;
using libsolvent::SolvationRequest;
using libsolvent::SolvationResult;
using libsolvent::SolventParameters;
using libsolvent::SwigOptions;
using libsolvent::Vec3;
using libsolvent::apply_amber_xvv;
using libsolvent::available_rism_solvents;
using libsolvent::available_solvents;
using libsolvent::load_amber_xvv;
using libsolvent::load_rism_bulk_susceptibility;
using libsolvent::parallel_capabilities;
using libsolvent::rism_solvent_parameters;
using libsolvent::solvent_parameters;

// Evaluate one complete request in the host's initialized Kokkos execution
// space. No runtime ownership, resource discovery, queue or batch submission.
// Returns host-owned values: coordinates in Angstrom, energies in eV and
// Cartesian gradients in eV/Angstrom. No request data is retained.
SolvationResult evaluate(const SolvationRequest& request);
} // namespace SolventKernals
