"""Synchronous SolventKernals interface (coordinates in Å, energies in eV).

Use solvate_cpu(...) on a single CPU thread; it needs no runtime setup.
Use evaluate(request) or solvate(...) for a host-initialized Kokkos backend.
"""

from libsolvent import (
    Accelerator, AmberXvvData, Atom, Bond, ChargeSource, ContinuumCavity,
    ContinuumIterationOptions, ContinuumSolver, DerivativeLevel, ElectronDensityPoint, HessianSource,
    DielectricWork, DielectricSweep,
    HessianPlan, HessianColumn, HessianAssembly,
    ModelKind, Molecule, ParallelBackend, ParallelOptions, RismClosure, SmdCdsPlan, SmdCdsTerms,
    RismAcceleration, RismHessianSeed, RismEquation, RismIterationOptions, RismLongRangePath,
    RismLongRangeTreatment, RismRadialSusceptibility, RismSite, SmdRadiiMode,
    SurfaceCpcmPlan, SurfaceCpcmResponse, SolvationRequest, SolvationResult, SolventParameters, SwigOptions, Vec3, __version__,
    apply_amber_xvv, available_rism_solvents, available_solvents, evaluate,
    evaluate_cpu, solvate_cpu, OzTwoGridEstimate, oz_two_grid_energy,
    OzTailCorrection, oz_lj_tail, oz_periodic_kh, oz_periodic_pse2, oz_periodic_two_grid_energy,
    oz_field_two_grid_energy,
    OzFragmentResult, oz_fragment_insertion, oz_field_fragment_insertion,
    OzPeriodicWork, OzPackingCycle, oz_periodic_work, oz_packing_cycle, oz_solvation_energy,
    OzInsertionReference, OzPressureResult, oz_pressure, oz_cubic_volume, oz_collective_insertion,
    oz_kh_field, oz_pse2_field, OzFieldResult, oz_wca_cavity,
    oz_pair_fields, oz_pair_indirect, oz_pair_kh,
    finalize_parallel, initialize_parallel, initialize_parallel_with_options,
    load_amber_xvv, make_request, parallel_capabilities, rism_solvent_parameters,
    solvent_parameters,
)

from .ensemble import ConformerEnsemble, EnsembleSolvation


def solvate(coordinates, charges, **options):
    """Evaluate a molecule with the active Kokkos runtime (Å, e, eV)."""
    return evaluate(make_request(coordinates, charges, **options))
