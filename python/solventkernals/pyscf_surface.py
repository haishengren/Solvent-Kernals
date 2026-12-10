"""Ground-state electrostatic C-PCM for PySCF, without density fitting or atom charges.

PySCF provides the SWIG surface and exact nuclear–Gaussian and AO-pair–Gaussian
integrals; SolventKernals solves the surface response. Geometry derivatives,
nonequilibrium solvent and excited states are not part of this adapter.
"""
import numpy as np
from pyscf import df, gto, lib
from pyscf.data import radii
from pyscf.dft import gen_grid
from pyscf.solvent import pcm
from libsolvent import SurfaceCpcmPlan

# Use the same Coulomb constant as the C++ public eV/Angstrom interface.
# In atomic units the Coulomb prefactor is exactly one.
EV_PER_AU = 14.3996454784255 / radii.BOHR


class FixedGeometryAO:
    """Optional exact packed AO integral map for a fixed Gaussian surface.

    This stores G_(ij),p only for i>=j. Forward contraction accounts for both
    off-diagonal density elements; the transposed contraction returns a symmetric
    Fock contribution. The cap covers persistent integral storage, not PySCF's
    temporary libcint workspace or the solvent solver. When it does not fit,
    the caller keeps using PySCF's native block-streamed evaluation.
    """
    def __init__(self, mol, surface, budget_mib):
        if budget_mib < 0 or not np.isfinite(budget_mib):
            raise ValueError('AO cache budget must be finite and nonnegative')
        self.integrals = None
        n = mol.nao
        required = n*(n+1)//2 * len(surface['grid_coords']) * 8
        if required == 0 or required > budget_mib*1024**2:
            return
        probes = gto.fakemol_for_charges(surface['grid_coords'], expnt=surface['charge_exp']**2)
        probes.cart = mol.cart
        self.integrals = df.incore.aux_e2(mol, probes, intor=mol._add_suffix('int3c2e'), aosym='s2ij')
        self.diagonal = np.cumsum(np.arange(1, n+1))-1

    def electronic_potential(self, dms):
        packed = lib.pack_tril(dms+dms.transpose(0,2,1))
        packed[:,self.diagonal] *= .5
        return packed @ self.integrals

    def reaction_matrix(self, q):
        return lib.unpack_tril(-(np.atleast_2d(q) @ self.integrals.T))


class SurfaceCPCM(pcm.PCM):
    """Use as mf = mf.PCM(SurfaceCPCM(mol)); mf.kernel().

    ao_cache_mib=64 by default; zero re-evaluates AO integrals in blocks.
    Call reset() after changing geometry or cavity/dielectric settings.
    """
    _keys = pcm.PCM._keys | {'relative_tolerance','history_size','ao_cache_mib','last_response'}

    def __init__(self, mol, *, relative_tolerance=1e-11, history_size=6, ao_cache_mib=64):
        super().__init__(mol)
        self.relative_tolerance = relative_tolerance
        self.history_size = history_size
        self.ao_cache_mib = ao_cache_mib
        self._ao = None
        self._plan = None
        self.last_response = None

    def reset(self, mol=None):
        self._ao = None
        self._plan = None
        self.last_response = None
        return super().reset(mol)

    def build(self, ng=None):
        if self.method.upper() not in ('C-PCM', 'CPCM'):
            raise ValueError('SurfaceCPCM implements only the offset-zero C-PCM model')
        if self.surface_discretization_method.upper() != 'SWIG':
            raise ValueError('SurfaceCPCM requires SWIG')
        table = self.radii_table
        if table is None:
            table = self.vdw_scale * pcm.modified_Bondi + self.r_probe / radii.BOHR
        if ng is None:
            ng = gen_grid.LEBEDEV_ORDER[self.lebedev_order]
        self.surface = pcm.gen_surface(self.mol, ng=ng, rad=table,
                                       surface_discretization_method='SWIG')
        coords, widths = self.surface['grid_coords'], self.surface['charge_exp']
        self._plan = SurfaceCpcmPlan(coords * radii.BOHR, widths / radii.BOHR,
                                     self.surface['switch_fun'], self.eps, self.history_size)
        nuclei = gto.fakemol_for_charges(self.mol.atom_coords(unit='Bohr'))
        probes = gto.fakemol_for_charges(coords, expnt=widths**2)
        self.v_grids_n = self.mol.atom_charges() @ gto.mole.intor_cross(
            self.mol._add_suffix('int2c2e'), nuclei, probes)
        self._ao = FixedGeometryAO(self.mol, self.surface, self.ao_cache_mib)
        self._intermediates = {}
        return self

    def _get_v(self, dms):
        if self._ao is not None and self._ao.integrals is not None:
            return self._ao.electronic_potential(dms)
        return super()._get_v(dms)

    def _get_vmat(self, q):
        if self._ao is not None and self._ao.integrals is not None:
            return self._ao.reaction_matrix(q)
        return super()._get_vmat(q)

    def _respond(self, v_au):
        self.last_response = self._plan.apply(v_au * EV_PER_AU, self.relative_tolerance)
        return np.asarray(self.last_response.charges_e)

    def _get_vind(self, dm):
        if self._plan is None:
            self.build()
        nao = dm.shape[-1]
        density = np.asarray(dm).reshape(-1, nao, nao)
        if len(density) == 2:
            density = density.sum(axis=0, keepdims=True)
        if len(density) != 1:
            raise ValueError('SurfaceCPCM expects one ground-state density')
        v = self.v_grids_n - self._get_v(density)[0]
        q = self._respond(v)
        self._intermediates.update(dm=density, q=q, q_sym=q, v_grids=v)
        return self.last_response.polarization_eV / EV_PER_AU, self._get_vmat(q)[0]

    def _B_dot_x(self, dms):
        if self._plan is None:
            self.build()
        nao = dms.shape[-1]
        potentials = -self._get_v(dms.reshape(-1, nao, nao))
        charges = np.asarray([self._respond(v) for v in potentials])
        return self._get_vmat(charges).reshape(dms.shape)

    def grad(self, dm):
        raise NotImplementedError('SurfaceCPCM has no nuclear-gradient implementation')

    def hess(self, dm):
        raise NotImplementedError('SurfaceCPCM has no nuclear-Hessian implementation')

    def to_gpu(self):
        raise NotImplementedError('SurfaceCPCM is a single-worker CPU response plan')
