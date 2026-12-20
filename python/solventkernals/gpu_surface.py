"""Optional fixed-geometry compact C-PCM for a GPU4PySCF SCF driver.

Only this adapter imports CuPy and GPU4PySCF.  Surface quadrature is shared
with the CPU implementation. All arrays used in successive SCF steps reside
on the current CUDA device. The host owns the CUDA context and stream.
"""
import cupy as cp
import cupyx
import numpy as np
from cupyx.scipy.linalg import solve_triangular
from gpu4pyscf.gto import int3c1e
from gpu4pyscf.solvent import pcm as gpu_pcm
from pyscf.data import radii
from pyscf.dft import gen_grid
from pyscf.solvent import pcm

from .pyscf_surface import _compact_surface


class CompactCPCM(gpu_pcm.PCM):
    """Point-coupled C-PCM. Use with gpu4pyscf.scf.RHF(mol).PCM(env).

    The full double-precision AO map is cached when it fits ao_cache_mib.
    Otherwise the GPU integral engine contracts directly with D and q.
    Reset before changing geometry, quadrature, or device.
    """

    _keys = gpu_pcm.PCM._keys | {
        'hydrogen_ng', 'ao_cache_mib', 'relative_tolerance', 'relative_residual'
    }

    def __init__(self, mol, *, hydrogen_ng=None, ao_cache_mib=256,
                 relative_tolerance=1.e-11):
        super().__init__(mol)
        self.surface_discretization_method = 'COMPACT'
        self.hydrogen_ng = hydrogen_ng
        self.ao_cache_mib = ao_cache_mib
        self.relative_tolerance = relative_tolerance

    def reset(self, mol=None):
        self._factor = self._ao = self._scale = self._matrix = None
        self.relative_residual = None
        return super().reset(mol)

    def build(self, ng=None):
        if (self.method.upper() not in ('CPCM', 'C-PCM')
                or self.surface_discretization_method.upper() != 'COMPACT'):
            raise ValueError('CompactCPCM requires compact C-PCM')
        if not np.isfinite(self.ao_cache_mib) or self.ao_cache_mib < 0:
            raise ValueError('Invalid AO cache budget')
        eps = self.get_eps()
        if not eps >= 1 or not 0 < self.relative_tolerance < 1:
            raise ValueError('Invalid C-PCM dielectric or tolerance')
        if self.lowmem_intermediate_storage:
            raise NotImplementedError('CompactCPCM requires a dense surface factor')
        mol = self.mol
        if ng is None:
            ng = gen_grid.LEBEDEV_ORDER[self.lebedev_order]
        table = self.radii_table
        if table is None:
            table = self.vdw_scale * pcm.modified_Bondi + self.r_probe / radii.BOHR
        grid = _compact_surface(mol, ng, table, self.hydrogen_ng)
        self.surface = {k: cp.asarray(v, order='C') if isinstance(v, np.ndarray) else v
                        for k, v in grid.items()}
        xyz = self.surface['grid_coords']
        _, s = gpu_pcm.get_D_S(self.surface, with_S=True, with_D=False)
        self._scale = cp.reciprocal(cp.sqrt(s.diagonal()))
        self._matrix = s * self._scale[:, None] * self._scale[None, :]
        with cupyx.errstate(linalg='raise'):
            self._factor = cp.linalg.cholesky(self._matrix)
        d = xyz[:, None, :] - cp.asarray(mol.atom_coords())
        self.v_grids_n = (1 / cp.linalg.norm(d, axis=2)) @ cp.asarray(mol.atom_charges(), dtype=cp.float64)
        self.intopt = int3c1e.VHFOpt(mol)
        self.intopt.build(1.e-14, aosym=True)
        self._ao = None
        if 8 * len(xyz) * mol.nao**2 <= self.ao_cache_mib * 1024**2:
            # GPU4PySCF 1.9 stages this uncontracted tensor in pinned host memory.
            ao = int3c1e.int1e_grids(mol, xyz, intopt=self.intopt)
            self._ao = cp.asarray(ao).reshape(len(xyz), -1)
        self._intermediates = {'f_epsilon': 1. - 1./eps}
        return self

    def _get_v(self, dms):
        if self._ao is None:
            return int3c1e.int1e_grids(self.mol, self.surface['grid_coords'],
                                      dm=dms, intopt=self.intopt)
        return dms.reshape(len(dms), -1) @ self._ao.T

    def _get_vmat(self, q):
        if self._ao is None:
            return -int3c1e.int1e_grids(self.mol, self.surface['grid_coords'],
                                       charges=q, intopt=self.intopt)
        return -(q @ self._ao).reshape(len(q), self.mol.nao, self.mol.nao)

    def _charges(self, v):
        b = self._scale[:, None] * v.T
        y = solve_triangular(self._factor, b, lower=True, check_finite=False)
        x = solve_triangular(self._factor, y, lower=True, trans='T', check_finite=False)
        err = cp.linalg.norm(self._matrix @ x - b, axis=0)
        norm = cp.linalg.norm(b, axis=0)
        self.relative_residual = float(cp.max(err / cp.where(norm == 0, 1., norm)))
        if not self.relative_residual <= self.relative_tolerance:
            raise ArithmeticError('Compact C-PCM solve failed its residual check')
        return -self._intermediates['f_epsilon'] * self._scale * x.T

    def _get_vind(self, dms):
        if self.frozen_dm0_for_finite_difference_without_response is not None:
            raise NotImplementedError('CompactCPCM requires a responsive density')
        dm = cp.asarray(dms).reshape(-1, self.mol.nao, self.mol.nao)
        if len(dm) == 2:
            dm = dm.sum(axis=0, keepdims=True)
        if len(dm) != 1 or cp.iscomplexobj(dm):
            raise ValueError('Expected one real ground-state density')
        if not self._intermediates:
            self.build()
        v = self.v_grids_n - self._get_v(dm)
        q = self._charges(v)
        self._intermediates.update(q=q[0], q_sym=q[0], v_grids=v[0])
        return .5 * (q[0] @ v[0]), self._get_vmat(q)[0]

    def _B_dot_x(self, dms):
        if not self._intermediates:
            self.build()
        dm = cp.asarray(dms).reshape(-1, self.mol.nao, self.mol.nao)
        return self._get_vmat(self._charges(-self._get_v(dm))).reshape(dms.shape)

    def to_cpu(self):
        from .pyscf_surface import SurfaceCPCM
        p = SurfaceCPCM(self.mol, surface_rule='compact', hydrogen_ng=self.hydrogen_ng,
                        relative_tolerance=self.relative_tolerance, fp32_cache=False,
                        ao_cache_mib=self.ao_cache_mib)
        p.eps = self.get_eps()
        p.radii_table = self.radii_table
        p.vdw_scale, p.r_probe, p.lebedev_order = self.vdw_scale, self.r_probe, self.lebedev_order
        return p

    def grad(self, dm):
        raise NotImplementedError('CompactCPCM has no nuclear derivatives')

    def hess(self, dm):
        raise NotImplementedError('CompactCPCM has no nuclear derivatives')
