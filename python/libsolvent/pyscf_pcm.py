"""PySCF PCM bridge backed by the native libsolvent solver.

The bridge keeps the PySCF ``PCM`` call shape (``kernel(dm)`` and ``grad(dm)``)
for a fixed nuclear cavity.  It evaluates a PySCF AO density on a numerical
grid, passes the resulting density quadrature to libsolvent, and projects the
returned reaction potential back to an AO matrix.  This makes it usable from
PySCF SCF drivers without linking PySCF into the C++ library.  The nuclear
gradient is analytical for the libsolvent cavity; density response and the
moving-grid derivative are outside this adapter's scope.
"""

from __future__ import annotations

import math

from pyscf.solvent.pcm import PCM as _PySCFPCM

from . import (
    Atom,
    ContinuumCavity,
    ContinuumSolver,
    DerivativeLevel,
    ElectronDensityPoint,
    ModelKind,
    Molecule,
    ParallelBackend,
    SolvationRequest,
    SolventParameters,
    Vec3,
    solve,
    EV_PER_HARTREE,
    BOHR_TO_ANGSTROM,
)


class PCM(_PySCFPCM):
    """A PySCF-shaped PCM object whose numerical kernel is libsolvent.

    ``mol`` is a PySCF :class:`gto.Mole`.  ``kernel(dm)`` returns a pair
    ``(energy_in_hartree, AO_potential_in_hartree)``.  The default cavity is
    SWIG with the 302-point Lebedev rule, matching PySCF's PCM default.
    """

    _backend = ParallelBackend.Serial
    _solve = staticmethod(solve)

    def __init__(self, mol):
        # Subclass the native PySCF PCM type so its SCF/gradient attachment
        # helpers recognise this object (the numerical kernel below remains
        # entirely in libsolvent).
        super().__init__(mol)
        self.mol = mol
        self.method = "IEF-PCM"
        self.vdw_scale = 1.0
        self.r_probe = 1.4
        self.radii_table = None
        self.lebedev_order = 29
        self.surface_discretization_method = "SWIG"
        self.eps = 78.3553
        self.max_cycle = 20
        self.conv_tol = 1e-7
        self.state_id = 0
        self.frozen = False
        self.equilibrium_solvation = False
        # Level 2 is a stable default for the AO-to-density bridge. Callers
        # can lower it for a smoke test or converge it for a production basis.
        self.grid_level = 2
        self.grid = None
        self.e = None
        self.v = None
        self._dm = None
        self._last_result = None
        self._last_grid = None

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self.grid = None
        self.e = None
        self.v = None
        self._dm = None
        self._last_result = None
        self._last_grid = None
        return self

    def check_sanity(self):
        if self.method.upper() not in {"IEF-PCM", "IEFPCM", "COSMO", "C-PCM", "CPCM"}:
            raise ValueError(f"unsupported libsolvent PCM method: {self.method}")
        if not math.isfinite(float(self.eps)) or float(self.eps) < 1.0:
            raise ValueError("eps must be finite and at least one")
        if int(self.lebedev_order) != 29:
            raise ValueError("libsolvent SWIG bridge currently supports lebedev_order=29")
        return self

    def dump_flags(self, verbose=None):
        return self

    def build(self, ng=None):
        # Geometry and density quadrature are built lazily by kernel(dm), as
        # PySCF may change the molecule or density after constructing PCM.
        return self

    def _atom_radii_angstrom(self):
        import numpy as np
        from pyscf.data import radii
        from pyscf.solvent.pcm import modified_Bondi

        charges = [int(z) for z in self.mol.atom_charges()]
        if self.radii_table is None:
            table = self.vdw_scale * modified_Bondi + self.r_probe / radii.BOHR
        elif hasattr(self.radii_table, "__getitem__"):
            table = self.radii_table
        else:
            table = np.asarray(self.radii_table)
        values = []
        for z in charges:
            try:
                value = float(table[z])
            except (IndexError, KeyError, TypeError):
                raise ValueError(f"no PySCF PCM radius for atomic number {z}")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid PCM radius for atomic number {z}: {value}")
            # PySCF stores its radii in Bohr; libsolvent uses Angstrom.
            values.append(value * float(radii.BOHR))
        return values

    @staticmethod
    def _density_matrix(dm):
        import numpy as np
        array = np.asarray(dm, dtype=float)
        if array.ndim == 3:
            array = array.sum(axis=0)
        if array.ndim != 2 or array.shape[0] != array.shape[1]:
            raise ValueError("dm must be a square AO density matrix")
        return array

    def _grid_and_density(self, dm):
        import numpy as np
        from pyscf import dft
        from pyscf.dft import numint

        grid = dft.gen_grid.Grids(self.mol)
        grid.level = int(self.grid_level)
        grid.build()
        coords_bohr = np.asarray(grid.coords, dtype=float)
        weights_bohr3 = np.asarray(grid.weights, dtype=float)
        ao = np.asarray(self.mol.eval_gto("GTOval_sph", coords_bohr), dtype=float)
        dm_array = self._density_matrix(dm)
        if np.max(np.abs(dm_array), initial=0.0) == 0.0:
            density_bohr3 = np.zeros(coords_bohr.shape[0], dtype=float)
        else:
            density_bohr3 = np.asarray(numint.eval_rho(self.mol, ao, dm_array), dtype=float)
            density_bohr3 = np.maximum(density_bohr3, 0.0)
        return grid, coords_bohr, weights_bohr3, ao, density_bohr3

    def _request(self, dm, derivative):
        import numpy as np
        dm_array = self._density_matrix(dm)
        grid, coords_bohr, weights_bohr3, ao, density_bohr3 = self._grid_and_density(dm_array)
        bohr = float(BOHR_TO_ANGSTROM)
        coords_angstrom = coords_bohr * bohr
        weights_angstrom3 = weights_bohr3 * bohr ** 3
        atoms = []
        radii_angstrom = self._atom_radii_angstrom()
        for index, atom in enumerate(self.mol.atom_charges()):
            xyz = self.mol.atom_coord(index, unit="Angstrom")
            atoms.append(Atom(int(atom), float(atom), radii_angstrom[index], Vec3(*map(float, xyz))))
        method = self.method.upper()
        if method == "COSMO":
            model = ModelKind.COSMO
        elif method in ("C-PCM", "CPCM"):
            # C-PCM uses the conductor scaling with offset zero; the native
            # COSMO model exposes that offset explicitly.
            model = ModelKind.COSMO
        else:
            model = ModelKind.IEFPCM
        solvent = SolventParameters()
        solvent.name = "pyscf"
        solvent.dielectric = float(self.eps)
        solvent.probe_radius = 0.0
        if method in ("C-PCM", "CPCM"):
            solvent.cosmo_dielectric_offset = 0.0
        request = SolvationRequest(
            Molecule(atoms), solvent, model, derivative
        )
        request.continuum_cavity = ContinuumCavity.SWIG
        request.continuum_solver = ContinuumSolver.MatrixFree
        request.swig.lebedev_points = 302
        request.parallel.backend = self._backend
        request.reaction_potential_points = [Vec3(*map(float, point)) for point in coords_angstrom]
        # The C++ request uses positive electron number density in A^-3 and
        # A^3 quadrature weights.  Zero density needs no electron source.
        if np.max(density_bohr3, initial=0.0) > 0.0:
            request.electron_density = [
                ElectronDensityPoint(Vec3(*map(float, point)),
                                      float(rho / bohr ** 3),
                                      float(weight * bohr ** 3))
                for point, rho, weight in zip(coords_angstrom, density_bohr3, weights_bohr3)
                if rho > 1e-12 and weight > 0.0
            ]
        self._last_grid = (grid, coords_bohr, weights_bohr3, ao, dm_array)
        return request

    def kernel(self, dm):
        import numpy as np
        self.check_sanity()
        request = self._request(dm, DerivativeLevel.Energy)
        result = self._solve(request)
        phi = np.asarray(result.reaction_potential, dtype=float)
        grid, coords_bohr, weights_bohr3, ao, dm_array = self._last_grid
        if phi.shape != (coords_bohr.shape[0],):
            raise RuntimeError("libsolvent did not return the requested reaction potential grid")
        phi_hartree = phi / float(EV_PER_HARTREE)
        # Electron charge is negative, hence the minus sign in the AO
        # potential.  The reaction potential is sampled in eV per positive e.
        vmat = -np.einsum("pi,p,p,pj->ij", ao, weights_bohr3, phi_hartree, ao)
        self._dm = dm_array
        self._last_result = result
        self.e = float(result.energy) / float(EV_PER_HARTREE)
        self.v = np.asarray(vmat, dtype=float)
        return self.e, self.v

    def get_veff(self, dm):
        return self.kernel(dm)

    def grad(self, dm):
        self.check_sanity()
        request = self._request(dm, DerivativeLevel.Gradient)
        result = self._solve(request)
        return [
            [float(point.x) * BOHR_TO_ANGSTROM / EV_PER_HARTREE,
             float(point.y) * BOHR_TO_ANGSTROM / EV_PER_HARTREE,
             float(point.z) * BOHR_TO_ANGSTROM / EV_PER_HARTREE]
            for point in result.gradient
        ]

    def pcm_for_scf(self, mf, dm=None):
        """Attach this solvent object through PySCF's SCF decorator."""
        from pyscf.solvent._attach_solvent import _for_scf
        return _for_scf(mf, self, dm)

    attach = pcm_for_scf


# Public alias with an explicit descriptive spelling. The class name remains
# ``PCM`` so PySCF post-SCF dispatch and its gradient wrapper recognise it.
LibSolventPCM = PCM


def patch_pyscf_pcm():
    """Replace ``pyscf.solvent.pcm.PCM`` with :class:`LibSolventPCM`.

    The function returns the previous ``(PCM, pcm_for_scf)`` entries so a
    caller can restore both. The patch is explicit and process-local;
    importing libsolvent never mutates PySCF globally.
    """
    return _patch_pcm_class(PCM)


def _patch_pcm_class(adapter):
    import pyscf.solvent.pcm as pcm
    previous = pcm.PCM
    previous_for_scf = pcm.pcm_for_scf
    pcm.PCM = adapter

    def _for_scf(method, solvent_obj=None, dm=None):
        from pyscf.solvent._attach_solvent import _for_scf as attach
        if solvent_obj is None:
            solvent_obj = adapter(method.mol)
        return attach(method, solvent_obj, dm)

    pcm.pcm_for_scf = _for_scf
    # Keep pyscf.solvent.PCM's dispatcher in place. It now sees the patched
    # class for PCM(mol) and the patched constructor for PCM(mf).
    return previous, previous_for_scf


def pcm_for_scf(mol):
    """Construct a :class:`LibSolventPCM` for a PySCF molecule."""
    return PCM(mol)


__all__ = ["LibSolventPCM", "PCM", "patch_pyscf_pcm", "pcm_for_scf"]
