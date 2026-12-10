"""Synchronous SolventKernals interface (coordinates in Å, energies in eV).

Use solvate_cpu(...) on a single CPU thread; it needs no runtime setup.
Use evaluate(request) or solvate(...) for a host-initialized Kokkos backend.
"""

from libsolvent import (
    Accelerator, AmberXvvData, Atom, Bond, ChargeSource, ContinuumCavity,
    ContinuumIterationOptions, ContinuumSolver, DerivativeLevel, ElectronDensityPoint, HessianSource,
    HessianPlan, HessianColumn, HessianAssembly,
    ModelKind, Molecule, ParallelBackend, ParallelOptions, RismClosure,
    RismAcceleration, RismHessianSeed, RismEquation, RismIterationOptions, RismLongRangePath,
    RismLongRangeTreatment, RismRadialSusceptibility, RismSite, SmdRadiiMode,
    SurfaceCpcmPlan, SurfaceCpcmResponse, SolvationRequest, SolvationResult, SolventParameters, SwigOptions, Vec3, __version__,
    apply_amber_xvv, available_rism_solvents, available_solvents, evaluate,
    evaluate_cpu, solvate_cpu,
    finalize_parallel, initialize_parallel, initialize_parallel_with_options,
    load_amber_xvv, make_request, parallel_capabilities, rism_solvent_parameters,
    solvent_parameters,
)


def solvate(coordinates, charges, **options):
    """Evaluate a molecule with the active Kokkos runtime (Å, e, eV)."""
    return evaluate(make_request(coordinates, charges, **options))
