"""Python interface for the libsolvent implicit-solvation library.

The extension keeps the native value-based API available for advanced
drivers. ``solvate`` accepts coordinate/charge arrays normally supplied by
quantum-chemistry programs. Native energies are eV and gradients are
eV/Angstrom; ``pyscf_pcm`` converts to PySCF's Hartree/Hartree per Bohr units.
"""

from ._libsolvent import *  # noqa: F401,F403
from . import _libsolvent as _native
__version__ = _native.__version__

EV_PER_HARTREE = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903


def _enum_value(value, enum_type, aliases):
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str):
        raise TypeError(f"expected {enum_type.__name__} or str, got {type(value)!r}")
    key = value.strip().lower().replace("_", "-")
    try:
        return aliases[key]
    except KeyError as error:
        choices = ", ".join(sorted(aliases))
        raise ValueError(f"unknown {enum_type.__name__} {value!r}; choose {choices}") from error


_MODELS = {
    "iefpcm": ModelKind.IEFPCM,
    "ief-pcm": ModelKind.IEFPCM,
    "pcm": ModelKind.IEFPCM,
    "cosmo": ModelKind.COSMO,
    "smd": ModelKind.SMD,
    "rism3d": ModelKind.RISM3D,
    "3d-rism": ModelKind.RISM3D,
}
_DERIVATIVES = {
    "energy": DerivativeLevel.Energy,
    "gradient": DerivativeLevel.Gradient,
    "hessian": DerivativeLevel.Hessian,
}
_BACKENDS = {
    "auto": ParallelBackend.Auto,
    "serial": ParallelBackend.Serial,
    "kokkos": ParallelBackend.Kokkos,
    "mpi": ParallelBackend.MPI,
}


def _coordinates(value):
    rows = list(value)
    output = []
    for index, row in enumerate(rows):
        xyz = list(row)
        if len(xyz) != 3:
            raise ValueError(f"coordinates[{index}] must contain exactly three values")
        output.append(tuple(float(component) for component in xyz))
    return output


def solvate(coordinates, charges, *, atomic_numbers=None, model="iefpcm",
            solvent="water", derivatives="energy", radii=None,
            parallel=None, **options):
    """Evaluate implicit solvation for Cartesian coordinates and point charges.

    Coordinates are Angstrom, charges are elementary-charge units, and the
    native result uses eV. ``atomic_numbers`` is optional for IEFPCM/COSMO but
    should be supplied for intrinsic SMD radii. Extra keywords matching a
    :class:`SolvationRequest` field are assigned directly.
    """
    return solve(make_request(coordinates, charges, atomic_numbers=atomic_numbers,
                              model=model, solvent=solvent, derivatives=derivatives,
                              radii=radii, parallel=parallel, **options))


def solvate_cpu(coordinates, charges, **options):
    """One serial CPU calculation without runtime setup (angstrom, e, eV).

    The arguments are the same as for make_request. Defaults: water, IEFPCM,
    1.5 angstrom atomic radii, and energy only.
    """
    return evaluate_cpu(make_request(coordinates, charges, **options))


def make_request(coordinates, charges, *, atomic_numbers=None, model="iefpcm",
                 solvent="water", derivatives="energy", radii=None,
                 parallel=None, **options):
    """Build a native request without starting a numerical runtime."""
    xyz = _coordinates(coordinates)
    q = [float(value) for value in charges]
    if len(q) != len(xyz):
        raise ValueError("coordinates and charges must have equal length")
    if atomic_numbers is None:
        numbers = [0] * len(xyz)
    else:
        numbers = [int(value) for value in atomic_numbers]
        if len(numbers) != len(xyz):
            raise ValueError("coordinates and atomic_numbers must have equal length")
    if radii is None:
        atom_radii = [1.5] * len(xyz)
    else:
        atom_radii = [float(value) for value in radii]
        if len(atom_radii) != len(xyz):
            raise ValueError("coordinates and radii must have equal length")
    selected_model = _enum_value(model, ModelKind, _MODELS)
    selected_derivatives = _enum_value(derivatives, DerivativeLevel, _DERIVATIVES)
    atoms = [Atom(numbers[i], q[i], atom_radii[i], Vec3(*xyz[i]))
             for i in range(len(xyz))]
    if isinstance(solvent, SolventParameters):
        selected_solvent = solvent
    elif selected_model == ModelKind.RISM3D and str(solvent).strip().lower() in {
            "water", "h2o", "tip3p", "water-tip3p", "spc", "spc-water",
            "spce", "spc/e"}:
        selected_solvent = rism_solvent_parameters(str(solvent))
    else:
        selected_solvent = solvent_parameters(str(solvent))
    request = SolvationRequest(Molecule(atoms), selected_solvent,
                               selected_model, selected_derivatives)
    if parallel is not None:
        if isinstance(parallel, str):
            request.parallel.backend = _enum_value(parallel, ParallelBackend, _BACKENDS)
        elif isinstance(parallel, ParallelOptions):
            request.parallel = parallel
        else:
            raise TypeError("parallel must be a ParallelOptions object or backend name")
    for key, value in options.items():
        if not hasattr(request, key):
            raise TypeError(f"unknown SolvationRequest option {key!r}")
        setattr(request, key, value)
    return request


def pyscf_pcm(coordinates, charges, *, eps=78.3553, probe_radius=1.4,
              derivatives="gradient", atomic_numbers=None, radii=None,
              parallel="serial", **options):
    """Return an IEFPCM result as ``(Hartree, Hartree/Bohr gradient)``.

    This is the point-charge/geometry adapter used when replacing a PySCF PCM
    call. For diagnostics or non-PySCF consumers, use :func:`solvate` and keep
    the native eV/eV-per-Angstrom result object.
    """
    # PySCF's PCM default is the SWIG switching/Gaussian discretisation. Use
    # the scalable MatrixFree implementation of that same equation unless
    # the caller explicitly supplies another validated cavity/solver pair.
    options.setdefault("continuum_cavity", ContinuumCavity.SWIG)
    options.setdefault("continuum_solver", ContinuumSolver.MatrixFree)
    solvent = SolventParameters()
    solvent.name = "pyscf"
    solvent.dielectric = float(eps)
    solvent.probe_radius = float(probe_radius)
    result = solvate(coordinates, charges, atomic_numbers=atomic_numbers,
                     radii=radii, model="iefpcm", solvent=solvent,
                     derivatives=derivatives, parallel=parallel, **options)
    energy = result.energy / EV_PER_HARTREE
    if result.gradient:
        factor = BOHR_TO_ANGSTROM / EV_PER_HARTREE
        gradient = [[point.x * factor, point.y * factor, point.z * factor]
                    for point in result.gradient]
    else:
        gradient = []
    return energy, gradient


def __getattr__(name):
    # Keep NumPy/PySCF optional for users of the low-level pybind API.
    if name in {"LibSolventPCM", "PCM", "pcm_for_scf", "patch_pyscf_pcm"}:
        from .pyscf_pcm import LibSolventPCM, PCM, pcm_for_scf, patch_pyscf_pcm
        globals().update(LibSolventPCM=LibSolventPCM, PCM=PCM,
                        pcm_for_scf=pcm_for_scf, patch_pyscf_pcm=patch_pyscf_pcm)
        return globals()[name]
    raise AttributeError(name)


__all__ = [name for name in globals() if not name.startswith("_")]
__all__ += ["LibSolventPCM", "PCM", "pcm_for_scf", "patch_pyscf_pcm"]
