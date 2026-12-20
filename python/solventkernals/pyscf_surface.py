"""Ground-state electrostatic C-PCM and IEF-PCM for PySCF with AO densities.

PySCF provides the SWIG surface and nuclear–Gaussian integrals. SolventKernals
evaluates shared S/SP integrals directly and delegates other bases to PySCF. An optional density fit
applies only to the post-SCF mesh difference. For relaxed SMD derivatives use
PreparedSMD.nuclear_derivatives after a double-precision equilibrium SCF.
"""
import warnings
from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy import linalg, integrate
from scipy.spatial.distance import cdist
from pyscf import df, gto, lib
from pyscf.data import radii
from pyscf.dft import gen_grid
from pyscf.solvent import pcm
from libsolvent import EV_PER_HARTREE, SurfaceCpcmPlan, _native

# Use the same Coulomb constant as the C++ public eV/Angstrom interface.
# In atomic units the Coulomb prefactor is exactly one.
EV_PER_AU = 14.3996454784255 / radii.BOHR


class _MonopoleCache:
    """Packed AO products split into FP64 monopoles and FP32 remainders."""

    def __init__(self, ao, count):
        m = ao.mol
        self.overlap = lib.pack_tril(m.intor_symmetric('int1e_ovlp'))
        atoms = m.aoslice_by_atom()
        owner = np.repeat(np.arange(m.natm, dtype=np.int32), atoms[:, 3]-atoms[:, 2])
        i, j = np.tril_indices(m.nao)
        self.left, self.right = owner[i], owner[j]
        nuclei = gto.fakemol_for_charges(m.atom_coords())
        probes = gto.fakemol_for_charges(ao._coords[:count], expnt=ao._exps[:count])
        self.unit = gto.mole.intor_cross(m._add_suffix('int2c2e'), nuclei, probes)
        self.residual = np.empty((count, ao._pairs), dtype=np.float32)
        # Bound FP64 temporaries even when the compressed map fits in full.
        for first in range(0, count, ao._block):
            sl = slice(first, min(first+ao._block, count))
            block = ao._map(sl)
            unit = self.unit[:, sl]
            block -= (.5*self.overlap[:, None]) * (unit[self.left] + unit[self.right])
            self.residual[sl] = block.T

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.residual, self.unit, self.overlap,
                                       self.left, self.right))

    def apply(self, x, transpose):
        if np.iscomplexobj(x):
            return self.apply(x.real, transpose) + 1j*self.apply(x.imag, transpose)
        y = _native._pcm_ao_product(self.residual, x, transpose)
        if transpose:
            v = x @ self.unit.T
            y += .5*self.overlap * (v[:, self.left] + v[:, self.right])
        else:
            weight = (.5*x*self.overlap).T
            pop = np.zeros((self.unit.shape[0], len(x)))
            np.add.at(pop, self.left, weight)
            np.add.at(pop, self.right, weight)
            y += pop.T @ self.unit
        return y


def _sp_shells(mol):
    """Pair only S/P contractions sharing a center and identical exponents."""
    groups = {}
    coords = mol.atom_coords()
    for i, first in enumerate(mol.ao_loc_nr()[:-1]):
        l = mol.bas_angular(i)
        if l > 1 or mol.bas_nctr(i) != 1:
            return None
        a = mol.bas_atom(i)
        e = tuple(mol.bas_exp(i))
        group = groups.setdefault((a,e), [coords[a], -1, -1, e, (), ()])
        if group[1+l] != -1:
            return None
        group[1+l] = int(first)
        group[4+l] = mol._libcint_ctr_coeff(i)[:,0] * np.sqrt((2*l+1)/(4*np.pi))
    if not groups or any(g[1]<0 for g in groups.values()):
        return None
    return list(groups.values())


class FixedGeometryAO:
    """Optional packed AO integral map for a fixed Gaussian surface.

    This stores G_(ij),p only for i>=j. Forward contraction accounts for both
    off-diagonal density elements; the transposed contraction returns a symmetric
    Fock contribution. The cap covers persistent integral storage, not PySCF's
    temporary libcint workspace or the solvent solver. Cache as many complete
    columns as the budget allows, and stream the rest with the same packing.
    """
    def __init__(self, mol, surface, budget_mib, fp32_cache=True, *, sp_integrals=False, point_probe=False):
        if budget_mib < 0 or not np.isfinite(budget_mib):
            raise ValueError('AO cache budget must be finite and nonnegative')
        self.mol = mol
        self._coords = surface['grid_coords']
        self._point_probe = point_probe
        self._exps = (np.full(len(self._coords), 1.e16) if point_probe
                      else surface['charge_exp']**2)
        self._intor = mol._add_suffix('int3c2e')
        self._sp = _sp_shells(mol) if sp_integrals else None
        n = mol.nao
        self.diagonal = np.cumsum(np.arange(1, n+1))-1
        self._pairs = n*(n+1)//2
        column_bytes = 8*self._pairs
        self._size = len(self._coords)
        self._block = max(1, (16*1024**2)//column_bytes)
        budget = int(budget_mib*1024**2)
        self.integrals = self._compact = None
        if fp32_cache:
            # One packed double overlap and two int32 owners per AO pair;
            # one double potential per atom and one float residual per pair.
            available = max(0, budget - 16*self._pairs)
            self.cached_points = min(self._size, available//(4*self._pairs + 8*mol.natm))
            if self.cached_points:
                self._compact = _MonopoleCache(self, self.cached_points)
        else:
            self.cached_points = min(self._size, budget//column_bytes)
            if self.cached_points:
                self.integrals = self._map(slice(self.cached_points))

    @property
    def cache_bytes(self):
        """Persistent integral payload, including compact-map metadata."""
        if self._compact is not None:
            return self._compact.nbytes
        return 0 if self.integrals is None else self.integrals.nbytes

    def _map(self, sl):
        if self._sp is not None:
            return _native._pcm_sp_map(self._sp, self._coords[sl], self._exps[sl], self._point_probe)
        probes = gto.fakemol_for_charges(self._coords[sl], expnt=self._exps[sl])
        probes.cart = self.mol.cart
        return df.incore.aux_e2(self.mol, probes, intor=self._intor, aosym='s2ij')

    def _blocks(self):
        if self.integrals is not None:
            yield slice(self.cached_points), self.integrals
        for start in range(self.cached_points, self._size, self._block):
            sl = slice(start, min(start+self._block, self._size))
            yield sl, self._map(sl)

    def electronic_potential(self, dms):
        packed = lib.pack_tril(dms+dms.transpose(0,2,1))
        packed[:,self.diagonal] *= .5
        if self.integrals is not None and self.cached_points == self._size:
            return packed @ self.integrals
        values = np.empty((len(dms), self._size), dtype=np.result_type(packed, float))
        if self._compact is not None:
            values[:, :self.cached_points] = self._compact.apply(packed, False)
        for sl, block in self._blocks():
            values[:, sl] = packed @ block
        return values

    def reaction_matrix(self, q):
        q = np.asarray(q).reshape(-1, self._size)
        if self.integrals is not None and self.cached_points == self._size:
            return lib.unpack_tril(-(q @ self.integrals.T))
        packed = np.zeros((len(q), self._pairs), dtype=np.result_type(q, float))
        if self._compact is not None:
            packed -= self._compact.apply(q[:, :self.cached_points], True)
        for sl, block in self._blocks():
            packed -= q[:, sl] @ block.T
        return lib.unpack_tril(packed)


class _FixedSurface(pcm.PCM):
    def _get_v(self, dms):
        if self._ao is not None:
            return self._ao.electronic_potential(dms)
        return super()._get_v(dms)

    def _get_vmat(self, q):
        if self._ao is not None:
            return self._ao.reaction_matrix(q)
        return super()._get_vmat(q)


def _compact_surface(mol, ng, table, hydrogen_ng):
    """Use a Gaussian FWHM exposure window and optional H-specific quadrature."""
    centers = mol.atom_coords()
    z = np.array([gto.charge(e) for e in mol.elements])
    radii_j = np.asarray(table)[z]
    counts = np.where(z == 1, hydrogen_ng if hydrogen_ng is not None else ng, ng)
    if np.any(radii_j <= 0) or not np.isfinite(radii_j).all():
        raise ValueError('Compact C-PCM requires positive, finite radii')
    grids = {}
    for n in (ng, hydrogen_ng):
        if n is None:
            continue
        if not isinstance(n, (int, np.integer)) or n not in pcm.XI:
            raise ValueError('Unsupported compact C-PCM Lebedev grid')
        grids[n] = gen_grid.MakeAngularGrid(n)
    # The Gaussian of a mean-area node has zeta = XI / (R sqrt(4 pi/N)).
    # Keep the SWIG volume shift but resolve the seam on this length scale.
    xi = np.array([pcm.XI[n] for n in counts])
    width = 2*np.sqrt(np.log(2)*4*np.pi/counts)*radii_j/xi
    ratio = radii_j/width
    inner = radii_j - width*(.5 + ratio - np.sqrt(ratio**2 - 1/28))
    owner = np.repeat(np.arange(mol.natm), counts)
    grid = np.vstack([grids[n] for n in counts])
    coords = centers[owner] + radii_j[owner, None]*grid[:, :3]
    exposure = np.empty(len(coords))
    # Bound the point-by-atom temporary, including on a fine angular grid.
    block = max(1, 262144//mol.natm)
    for start in range(0, len(coords), block):
        sl = slice(start, start+block)
        t = cdist(coords[sl], centers)
        t -= inner
        t /= width
        t[np.arange(len(t)), owner[sl]] = 1.
        np.clip(t, 0., 1., out=t)
        exposure[sl] = np.prod(np.minimum(1., t*t*t*(10 + t*(6*t - 15))), axis=1)
    weights = 4*np.pi*grid[:, 3]
    keep = weights*exposure > 1.e-16
    atom = owner[keep]
    r, w, f = radii_j[atom], weights[keep], exposure[keep]
    offsets = np.r_[0, np.cumsum(np.bincount(atom, minlength=mol.natm))]
    return dict(ng=ng, ng_by_atom=counts, atom_coords=centers, R_in_J=inner,
                R_sw_J=width, grid_coords=coords[keep], norm_vec=grid[keep, :3],
                weights=w, R_vdw=r, charge_exp=xi[atom]/(r*np.sqrt(w)),
                switch_fun=f, area=w*r*r*f,
                gslice_by_atom=np.column_stack((offsets[:-1], offsets[1:])).tolist())


class SurfaceCPCM(_FixedSurface):
    """Use as mf = mf.PCM(SurfaceCPCM(mol)); mf.kernel().

    surface_rule='compact' uses point collocation and a Gaussian FWHM seam.
    hydrogen_ng optionally overrides the compact H grid (points, not order).
    ao_cache_mib=64 by default; zero re-evaluates AO integrals in blocks.
    fp32_cache stores only the non-monopole AO remainder in single precision.
    factor_mib caps a separate FP64 Cholesky factor; zero selects recycled CG.
    Call reset() after changing geometry or cavity/dielectric settings.
    """
    _keys = pcm.PCM._keys | {'relative_tolerance','history_size','ao_cache_mib','fp32_cache','last_response','factor_mib','hydrogen_ng'}

    def __init__(self, mol, *, relative_tolerance=1e-11, history_size=6, ao_cache_mib=64, fp32_cache=True,
                 factor_mib=32, surface_rule='SWIG', hydrogen_ng=None):
        super().__init__(mol)
        self.surface_discretization_method = surface_rule
        self.hydrogen_ng = hydrogen_ng
        self.factor_mib = factor_mib
        self._factor = None
        self.relative_tolerance = relative_tolerance
        self.history_size = history_size
        self.ao_cache_mib = ao_cache_mib
        self.fp32_cache = fp32_cache
        self._ao = None
        self._plan = None
        self.last_response = None

    def reset(self, mol=None):
        self._factor = None
        self._ao = None
        self._plan = None
        self.last_response = None
        return super().reset(mol)

    def build(self, ng=None):
        if self.factor_mib < 0 or not np.isfinite(self.factor_mib):
            raise ValueError('Factor budget must be finite and nonnegative')
        if self.method.upper() not in ('C-PCM', 'CPCM'):
            raise ValueError('SurfaceCPCM implements only the offset-zero C-PCM model')
        rule = self.surface_discretization_method.upper()
        if rule not in ('SWIG', 'COMPACT'):
            raise ValueError('SurfaceCPCM requires SWIG or compact')
        compact = rule == 'COMPACT'
        if not compact and self.hydrogen_ng is not None:
            raise ValueError('hydrogen_ng requires a compact surface')
        table = self.radii_table
        if table is None:
            table = self.vdw_scale * pcm.modified_Bondi + self.r_probe / radii.BOHR
        if ng is None:
            ng = gen_grid.LEBEDEV_ORDER[self.lebedev_order]
        if compact:
            self.surface = _compact_surface(self.mol, ng, table, self.hydrogen_ng)
        else:
            self.surface = pcm.gen_surface(self.mol, ng=ng, rad=table,
                                           surface_discretization_method='SWIG')
        coords, widths = self.surface['grid_coords'], self.surface['charge_exp']
        self._plan = SurfaceCpcmPlan(coords * radii.BOHR, widths / radii.BOHR,
                                     self.surface['switch_fun'], self.eps, self.history_size)
        self._factor = None
        n = self._plan._active_size
        if 0 < n*n*8 <= self.factor_mib*1024**2 and self.eps != 1:
            # Fortran upper triangle transposed is the contiguous lower
            # triangle consumed by the CPU plan. No copy on each SCF iteration.
            upper, _ = linalg.cho_factor(self._plan._matrix_copy().T,
                                         overwrite_a=True, check_finite=False)
            self._factor = upper.T
        if compact:
            self.v_grids_n = (1./cdist(coords, self.mol.atom_coords())) @ self.mol.atom_charges()
        else:
            nuclei = gto.fakemol_for_charges(self.mol.atom_coords(unit='Bohr'))
            probes = gto.fakemol_for_charges(coords, expnt=widths**2)
            self.v_grids_n = self.mol.atom_charges() @ gto.mole.intor_cross(
                self.mol._add_suffix('int2c2e'), nuclei, probes)
        self._ao = FixedGeometryAO(self.mol, self.surface, self.ao_cache_mib,
                                   self.fp32_cache, sp_integrals=True, point_probe=compact)
        self._intermediates = {}
        return self

    def _respond(self, v_au):
        v = v_au * EV_PER_AU
        if self._factor is None:
            self.last_response = self._plan.apply(v, self.relative_tolerance)
        else:
            self.last_response = self._plan._apply_factored(v, self.relative_tolerance, self._factor)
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


def smd_cds_plan(mol, *, probe_radius=.4):
    """Build intrinsic SMD CDS from PySCF geometry; probe in Angstrom, energy in eV.

    Uses element identities even for ECP atoms and distance-based connectivity.
    Rebuild after a geometry change. For an explicit bond graph construct
    SmdCdsPlan directly from a native Molecule.
    """
    atoms = []
    for i, xyz in enumerate(mol.atom_coords(unit='Angstrom')):
        z = gto.charge(mol.atom_symbol(i))
        if z <= 0:
            raise ValueError('SMD CDS requires real atoms, not ghost centers')
        atoms.append(_native.Atom(z, 0., 1.5, _native.Vec3(*xyz)))
    return _native.SmdCdsPlan(_native.Molecule(atoms), probe_radius)


def smd_donor_radii(mol, hbond_acidity, oh_bonds):
    """Final SWIG radii in bohr with a local containment cap for neutral O-H.

    Provide zero-based (oxygen, hydrogen) pairs from the host topology, one
    per hydroxyl oxygen. Recompute when geometry or solvent acidity changes.
    This modifies only the electrostatic boundary, not the SMD CDS term.
    """
    result, bonds = _hydroxyl_sites(mol, hbond_acidity, oh_bonds)
    for i, j, distance in bonds:
        result[i] = min(result[i], result[j] + distance)
    return result


def smd_donor_sector(mol, solvent, oh_bonds):
    """Return (radii, offsets) in bohr for a directional hydroxyl cavity.

    Supply a parameterized SMD solvent and zero-based neutral (O, H) bonds,
    one per hydroxyl. Only the oxygen sphere changes. Use both arrays with
    PreparedIEFPCM at this geometry; leave the solvent's CDS term unchanged.
    """
    from pyscf.solvent import smd

    a, b = solvent.smd_hbond_acidity, solvent.smd_hbond_basicity
    if not solvent.smd_parameterized or not np.isfinite(b) or b < 0:
        raise ValueError('Expected an SMD solvent with nonnegative basicity')
    r, bonds = _hydroxyl_sites(mol, a, oh_bonds)
    x = mol.atom_coords()
    offset = np.zeros_like(x)
    front = smd.smd_radii(max(a, b))[8]
    for i, j, d in bonds:
        # Solid-angle fraction of the candidate oxygen surface inside H.
        f = np.clip((r[j]**2 - (d-front)**2)/(4*d*front), 0., 1.)
        if f > 0 and front < r[i]:
            # Match the sector volume on the isolated O sphere, fixing its rear pole.
            radius = np.cbrt(r[i]**3 - f*(r[i]**3-front**3))
            offset[i] = (radius-r[i]) * (x[j]-x[i])/d
            r[i] = radius
    return r, offset


def _hydroxyl_sites(mol, hbond_acidity, oh_bonds):
    from operator import index
    from pyscf.solvent import smd

    z = mol.atom_charges()
    if not np.isfinite(hbond_acidity) or hbond_acidity < 0 or mol.has_ecp() or np.any(z <= 0):
        raise ValueError('Expected nonnegative solvent acidity and real all-electron centres')
    coords = mol.atom_coords()
    result = smd.smd_radii(hbond_acidity)[z].copy()
    seen = set()
    bonds = []
    for oxygen, hydrogen in oh_bonds:
        i, j = index(oxygen), index(hydrogen)
        if not (0 <= i < len(z) and 0 <= j < len(z) and z[i] == 8 and z[j] == 1):
            raise ValueError('Expected zero-based (oxygen, hydrogen) atom indices')
        if i in seen or j in seen:
            raise ValueError('Specify each hydroxyl atom only once')
        seen.update((i, j))
        distance = np.linalg.norm(coords[i] - coords[j])
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError('Invalid O-H distance')
        bonds.append((i, j, distance))
    return result, bonds


def _atomic_swig(centers, lengths, ng):
    """SWIG sphere owners indexed by atom instead of by element."""
    from scipy.spatial.distance import cdist

    grid = gen_grid.MakeAngularGrid(ng)
    w = 4*np.pi*grid[:, 3]
    if np.any(w <= 0):
        raise ValueError('Atomic SWIG radii require a positive angular quadrature')
    width = lengths * np.sqrt(14./ng)
    inner = lengths - width*(0.5 + lengths/width - np.sqrt((lengths/width)**2 - 1./28))
    # Process one owner at a time: buried points never enter the dense solver.
    blocks = []
    slices = []
    end = 0
    for i, radius in enumerate(lengths):
        x = centers[i] + radius*grid[:, :3]
        d = (cdist(x, centers) - inner)/width
        d[:, i] = 1.
        d[d < 1.e-8] = 0.
        switch = pcm.switch_h(d).prod(axis=1)
        keep = switch*w > 1.e-16
        idx = np.flatnonzero(keep)
        blocks.append((x[idx], grid[idx, :3], w[idx], switch[idx], np.full(len(idx), radius)))
        slices.append([end, end+len(idx)])
        end += len(idx)
    xyz, normals, weight, switch, r = (np.concatenate(a) for a in zip(*blocks, strict=True))
    return dict(grid_coords=xyz, norm_vec=normals, weights=weight, switch_fun=switch,
                R_vdw=r, charge_exp=pcm.XI[ng]/(r*np.sqrt(weight)),
                area=weight*r**2*switch, gslice_by_atom=slices, atom_coords=centers,
                R_in_J=inner, R_sw_J=width, ng=ng)


@dataclass(frozen=True)
class IEFRefinement:
    """Two reaction energies at the same density; possibly both RI estimates."""
    coarse_hartree: float
    fine_hartree: float
    coarse_points: int
    fine_points: int
    relative_residual: float

    @property
    def delta_hartree(self):
        return self.fine_hartree - self.coarse_hartree


def _probes(surface):
    return gto.fakemol_for_charges(surface['grid_coords'], expnt=surface['charge_exp']**2)


def _ief_energy(surface, f, v, rtol):
    """Solve (I - f DA/2pi) S q = -f (I - DA/2pi) v without forming K."""
    from scipy.sparse.linalg import LinearOperator, cg, gmres

    if f == 0:
        return 0., 0.
    d, s = _native._swig_layers(surface['grid_coords'], surface['norm_vec'],
                                surface['charge_exp'], surface['switch_fun'], surface['R_vdw'])
    d *= surface['area'] / (-2*np.pi)
    rhs = -f * (v + d @ v)
    d *= f
    d.flat[::len(v)+1] += 1.
    # The second-kind operator is nonsymmetric. The single layer is a
    # Gaussian Coulomb Gram matrix with nonnegative exposure correction.
    y, status = gmres(d, rhs, rtol=rtol, atol=0., maxiter=20)
    if status:
        raise RuntimeError('IEF double-layer GMRES did not converge')
    diag = 1. / s.diagonal()
    pre = LinearOperator(s.shape, matvec=lambda z: diag*z, dtype=s.dtype)
    q, status = cg(s, y, M=pre, rtol=rtol, atol=0., maxiter=len(v))
    if status:
        raise RuntimeError('IEF single-layer CG did not converge')
    residual = np.linalg.norm(d @ (s @ q) - rhs)
    scale = np.linalg.norm(rhs)
    relative = residual / scale if scale else residual
    if not np.isfinite(relative) or relative > 10*rtol:
        raise RuntimeError(f'IEF refinement residual too large: {relative}')
    return .5 * (v @ q), float(relative)


class PreparedIEFPCM(_FixedSurface):
    """PySCF IEF-PCM with one LU for a fixed surface and dielectric.

    Use mf.PCM(PreparedIEFPCM(mol)). Reset after changing cavity parameters.
    Ground-state and fixed-geometry linear density response, in atomic units.
    fp32_cache stores the AO remainder after removing atom-centered monopoles
    in single precision. It is for fixed geometries, not nuclear derivatives.
    Use atom_radii_bohr for final per-site SWIG radii instead of radii_table.
    With these radii, atom_offsets_bohr may displace each sphere center from
    its own nucleus. Nuclear and electronic sources remain at the input geometry.
    This fixed-geometry path excludes exterior_mesh and nuclear derivatives.
    Set exterior_mesh to an ExteriorMesh for a variational shell approximation
    to volume polarization. This option does not implement nuclear derivatives.
    """

    _keys = pcm.PCM._keys | {'ao_cache_mib', 'fp32_cache', 'exterior_mesh', 'atom_radii_bohr', 'atom_offsets_bohr'}
    _methods = ('IEFPCM', 'IEF-PCM')

    def __init__(self, mol, *, ao_cache_mib=64, exterior_mesh=None, atom_radii_bohr=None,
                 atom_offsets_bohr=None, fp32_cache=True):
        super().__init__(mol)
        self.method = 'IEF-PCM'
        self.ao_cache_mib = ao_cache_mib
        self.fp32_cache = fp32_cache
        self.exterior_mesh = exterior_mesh
        self.atom_radii_bohr = atom_radii_bohr
        self.atom_offsets_bohr = atom_offsets_bohr
        self._ao = self._lu = self._eps = None
        self._volume = self._mesh = self._site_radii = self._offsets = None

    def reset(self, mol=None):
        self._ao = self._lu = self._eps = None
        self._volume = self._mesh = self._site_radii = self._offsets = None
        return super().reset(mol)

    def build(self, ng=None):
        self._build_surface(ng)
        self._prepare_operator()
        lu = self._factorize()
        self._ao = FixedGeometryAO(self.mol, self.surface, self.ao_cache_mib, self.fp32_cache)
        if self.exterior_mesh is not None:
            table = self.radii_table
            if table is None:
                table = self.vdw_scale * pcm.modified_Bondi + self.r_probe / radii.BOHR
            self._volume = self.exterior_mesh.build(self.mol, table, self.eps)
        self._mesh = self.exterior_mesh
        self._lu, self._eps = lu, self.eps
        return self

    def _build_surface(self, ng):
        self.reset()
        if self.method.upper() not in self._methods or not self.eps >= 1:
            raise ValueError('PreparedIEFPCM needs IEF-PCM and epsilon >= 1')
        if self.atom_radii_bohr is None:
            if self.atom_offsets_bohr is not None:
                raise ValueError('Supply atom_radii_bohr with atom_offsets_bohr')
            if self.surface_discretization_method.upper() != 'SWIG':
                super().build(ng=ng)
            else:
                table = self.radii_table
                if table is None:
                    table = self.vdw_scale * pcm.modified_Bondi + self.r_probe / radii.BOHR
                if ng is None:
                    ng = gen_grid.LEBEDEV_ORDER[self.lebedev_order]
                self._build_layers(pcm.gen_surface(self.mol, ng=ng, rad=table,
                                                   surface_discretization_method='SWIG'))
        else:
            self._build_atomic(ng)

    def _factorize(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error', linalg.LinAlgWarning)
            return linalg.lu_factor(self._intermediates['K'])

    def iter_dielectrics(self, epsilons):
        """Yield independent SCF environments for a common, fixed SWIG cavity.

        Uses the current settings, not any previous solution. Surface arrays
        and the AO map are shared; treat them as read-only. Consume one at a
        time to limit memory. Regroup if the solvent changes any site radius
        or center. The dielectric is the only solvent input changed here.
        """
        if (type(self) is not PreparedIEFPCM or self.exterior_mesh is not None
                or self.surface_discretization_method.upper() != 'SWIG' or self.frozen):
            raise ValueError('Expected ordinary, unfrozen SWIG IEF-PCM')
        values = tuple(float(eps) for eps in epsilons)
        if not all(eps >= 1 for eps in values):
            raise ValueError('Each dielectric must be at least one')
        if not values:
            return
        make = self._dielectric_factory()
        for eps in values:
            yield make(eps)

    def _dielectric_factory(self):
        base = copy(self)
        base.e = base.v = base._dm = None
        settings = {key: np.array(getattr(self, key), copy=True)
                    for key in ('atom_radii_bohr', 'atom_offsets_bohr', 'radii_table')
                    if getattr(self, key) is not None}
        for key, value in settings.items():
            setattr(base, key, value)
        # At f=1 the two operators span the entire dielectric family
        # together with S. No conductor solve or division by f is needed.
        base.eps = np.inf
        base._build_surface(None)
        base._ao = FixedGeometryAO(base.mol, base.surface, base.ao_cache_mib, base.fp32_cache)
        op = base._intermediates

        modes = None

        def make(eps, card=None):
            nonlocal modes
            env = copy(base)
            for key, value in settings.items():
                setattr(env, key, value.copy())
            env.eps = eps
            f = (eps-1)/(eps+1) if np.isfinite(eps) else 1.
            k = (1.-f)*op['S']
            k += f*op['K']
            env._intermediates = dict(op, K=k, R=f*op['R'], f_epsilon=f)
            if card is not None:
                if modes is None:
                    modes = _surface_modes(op)
                _screen_surface_modes(env._intermediates, card, modes)
            env._lu, env._eps = env._factorize(), eps
            return env
        return make

    def screening_derivative(self, dm):
        """Partial dG/df in Hartree, f=(eps-1)/(eps+1), fixed cavity and density.

        Also the slope of the stationary HF/KS solution total on a smooth
        branch. This is not dG/deps or a derivative of the SMD descriptors.
        """
        from .pyscf_embedding import _density

        if (type(self) not in (PreparedIEFPCM, PreparedSMD) or self.exterior_mesh is not None
                or self.surface_discretization_method.upper() != 'SWIG' or self.frozen):
            raise ValueError('Expected an unfrozen SWIG IEF-PCM or SMD boundary')
        self._ensure()
        d = _density(dm, self.mol.intor_symmetric('int1e_ovlp'), self.mol.nelectron)
        v = self.v_grids_n - self._get_v(d[None])[0]
        op = self._intermediates
        q = linalg.lu_solve(self._lu, op['R'] @ v)
        # Differentiate K q = R v directly, including at f=0.
        rhs = op['D'] @ (op['A'] * (v + op['S'] @ q)) / (2*np.pi) - v
        return float(.5 * (v @ linalg.lu_solve(self._lu, rhs)))

    def _build_atomic(self, ng):
        if self.surface_discretization_method.upper() != 'SWIG':
            raise ValueError('Per-atom radii require SWIG')
        if self.radii_table is not None or self.exterior_mesh is not None:
            raise ValueError('Per-atom radii replace radii_table and cannot use exterior_mesh')
        r = np.array(self.atom_radii_bohr, dtype=float, copy=True)
        if r.shape != (self.mol.natm,) or not np.all(np.isfinite(r) & (r > 0)):
            raise ValueError('Supply one positive, finite radius in bohr per atom')
        if ng is None:
            ng = gen_grid.LEBEDEV_ORDER[self.lebedev_order]
        centers = self.mol.atom_coords()
        if self.atom_offsets_bohr is not None:
            delta = np.array(self.atom_offsets_bohr, dtype=float, copy=True)
            if (delta.shape != centers.shape or not np.isfinite(delta).all()
                    or np.any(np.linalg.norm(delta, axis=1) >= r)):
                raise ValueError('Each offset must be a finite 3-vector shorter than its sphere radius')
            centers = centers + delta
            self._offsets = delta
        self._build_layers(_atomic_swig(centers, r, ng))
        self._site_radii = r

    def _build_layers(self, surface):
        self.surface = surface
        d, s = _native._swig_layers(surface['grid_coords'], surface['norm_vec'],
                                    surface['charge_exp'], surface['switch_fun'], surface['R_vdw'])
        f = (self.eps-1)/(self.eps+1) if np.isfinite(self.eps) else 1.
        # Reuse the DA buffer for R after forming K; no dense identity.
        rhs = d*surface['area']
        k = rhs @ s
        k *= -f/(2*np.pi)
        k += s
        rhs *= f/(2*np.pi)
        rhs.flat[::len(s)+1] -= f
        self._intermediates = dict(K=k, R=rhs, A=surface['area'], S=s, D=d, f_epsilon=f)
        nuclei = gto.fakemol_for_charges(self.mol.atom_coords())
        probes = _probes(surface)
        self.v_grids_n = self.mol.atom_charges() @ gto.mole.intor_cross(
            self.mol._add_suffix('int2c2e'), nuclei, probes)

    def refine_energy(self, dm, fine_order, *, auxbasis=None, rtol=1.e-10):
        """Return a fixed-density fine-minus-coarse IEF-PCM correction.

        Add delta_hartree once to the coarse solution energy. No orbital
        relaxation or derivative is included. With auxbasis, both terms
        of the difference use the same moment-constrained density fit;
        the original SCF and its reaction field are not changed.
        """
        from .pyscf_embedding import _coulomb_projection, _density

        if (type(self) is not PreparedIEFPCM or self.exterior_mesh is not None
                or self.surface_discretization_method.upper() != 'SWIG'):
            raise ValueError('Energy refinement requires unmodified SWIG IEF-PCM')
        if not 0 < rtol < 1:
            raise ValueError('Expected 0 < rtol < 1')
        ng = gen_grid.LEBEDEV_ORDER.get(fine_order)
        if ng not in pcm.XI:
            raise ValueError('Expected a supported SWIG Lebedev order')
        self._ensure()
        coarse = self.surface
        if ng <= coarse['ng'] or 'R_sw_J' not in coarse:
            raise ValueError('Use a finer Lebedev grid than the prepared SWIG surface')
        # Use the built sphere geometry, including radii of buried atoms.
        # SWIG defines R_sw = R sqrt(14/ng).
        lengths = coarse['R_sw_J'] * np.sqrt(coarse['ng']/14.)
        fine = _atomic_swig(coarse['atom_coords'], lengths, ng)
        m = self.mol
        d = _density(dm, m.intor_symmetric('int1e_ovlp'), m.nelectron)
        probes = _probes(fine)
        nuclei = gto.fakemol_for_charges(m.atom_coords())
        v = m.atom_charges() @ gto.mole.intor_cross(m._add_suffix('int2c2e'), nuclei, probes)
        if auxbasis is None:
            vc = self.v_grids_n - self._get_v(d[None])[0]
            v -= FixedGeometryAO(m, fine, 0).electronic_potential(d[None])[0]
        else:
            packed = lib.pack_tril(2*d)
            packed[self._ao.diagonal] *= .5
            aux, coeff = _coulomb_projection(m, auxbasis, packed=packed)
            vc = self.v_grids_n - coeff @ gto.mole.intor_cross('int2c2e', aux, _probes(coarse))
            v -= coeff @ gto.mole.intor_cross('int2c2e', aux, probes)
        q = linalg.lu_solve(self._lu, self._intermediates['R'] @ vc)
        ec = .5 * (vc @ q)
        ef, residual = _ief_energy(fine, self._intermediates['f_epsilon'], v, rtol)
        return IEFRefinement(float(ec), float(ef), len(vc), len(v), residual)

    def _prepare_operator(self):
        """Hook for fixed-geometry changes to the boundary equation."""

    def _ensure(self):
        if self._lu is None:
            self.build()
        elif (self.eps != self._eps or self.exterior_mesh != self._mesh
              or (self.atom_offsets_bohr is not self._offsets
                  and not np.array_equal(self.atom_offsets_bohr, self._offsets))
              or (self.atom_radii_bohr is not self._site_radii
                  and not np.array_equal(self.atom_radii_bohr, self._site_radii))
              or (self._site_radii is not None and (self.radii_table is not None
                  or self.surface_discretization_method.upper() != 'SWIG'))
              or self.method.upper() not in self._methods):
            raise ValueError('Changed PCM settings: reset and rebuild the surface')

    def _charges(self, v):
        # The discretized response need not be symmetric. The derivative of
        # 1/2 v^T K^-1 R v requires both the forward and adjoint actions.
        r = self._intermediates['R']
        q = linalg.lu_solve(self._lu, r @ v.T)
        adjoint = r.T @ linalg.lu_solve(self._lu, v.T, trans=1)
        return q.T, (q + adjoint).T * 0.5

    def _get_vind(self, dms):
        self._ensure()
        n = self.mol.nao
        dm = np.asarray(dms).reshape(-1, n, n)
        if len(dm) == 2:
            dm = dm.sum(axis=0, keepdims=True)
        if len(dm) != 1:
            raise ValueError('Expected a single ground-state density or two spins')
        v = self.v_grids_n - self._get_v(dm)
        q, sym = self._charges(v)
        self._intermediates.update(q=q[0], q_sym=sym[0], v_grids=v[0], dm=dm)
        energy, matrix = 0.5 * (v[0] @ sym[0]), self._get_vmat(sym)[0]
        if self._volume is not None:
            z = self._volume @ dm.reshape(-1)
            energy -= 0.5 * (z @ z)
            matrix -= (z @ self._volume).reshape(n, n)
        return energy, matrix

    def _B_dot_x(self, dms):
        self._ensure()
        n = self.mol.nao
        v = -self._get_v(np.asarray(dms).reshape(-1, n, n))
        _, sym = self._charges(v)
        result = self._get_vmat(sym).reshape(dms.shape)
        if self._volume is not None:
            x = dms.reshape(-1, n*n)
            result -= ((x @ self._volume.T) @ self._volume).reshape(dms.shape)
        return result

    def grad(self, dm):
        if self.fp32_cache or (self._ao is not None and self._ao._compact is not None):
            raise NotImplementedError('Rebuild with the full-precision AO map for gradients')
        if self.atom_radii_bohr is not None or self._site_radii is not None:
            raise NotImplementedError('No nuclear derivatives with per-atom radii')
        if self.exterior_mesh is not None or self._volume is not None:
            raise NotImplementedError('No nuclear gradient for exterior polarization')
        return super().grad(dm)

    def hess(self, dm):
        if self.fp32_cache or (self._ao is not None and self._ao._compact is not None):
            raise NotImplementedError('Rebuild with the full-precision AO map for Hessians')
        if self.atom_radii_bohr is not None or self._site_radii is not None:
            raise NotImplementedError('No nuclear derivatives with per-atom radii')
        if self.exterior_mesh is not None or self._volume is not None:
            raise NotImplementedError('No nuclear Hessian for exterior polarization')
        return super().hess(dm)

    def to_gpu(self):
        raise NotImplementedError('PreparedIEFPCM uses a CPU factorization')


def _volume_radius(x, r):
    """Equal-volume radius of a sphere union, in input length units."""
    grid = gen_grid.MakeAngularGrid(gen_grid.LEBEDEV_ORDER[41])
    cube = 0.
    for i, origin in enumerate(x):
        # Partition the union by power distance. A ray can enter the
        # owner's cell away from the nucleus, so clip both ends.
        dx = x-origin
        d2 = np.einsum('ij,ij->i', dx, dx)
        near = d2 < (r[i]+r)**2
        near[i] = False
        if not near.any():
            cube += r[i]**3
            continue
        if np.any(d2[near] == 0):
            raise ValueError('Quadrupolar PCM needs distinct sphere centers')
        b = (d2+r[i]**2-r**2)[near, None]
        proj = 2*dx[near] @ grid[:, :3].T
        t = np.divide(b, proj, out=np.zeros_like(proj), where=proj != 0)
        upper = np.min(t, axis=0, where=proj > 0, initial=r[i])
        lower = np.max(t, axis=0, where=proj < 0, initial=0.)
        outside = np.any((proj == 0) & (b < 0), axis=0)
        cube += grid[:, 3] @ np.where(outside, 0., np.maximum(0., upper**3-lower**3))
    return np.cbrt(cube)


def _spatial_reflection(card, wave, order=96):
    """Static planar reflection at each tangential wave number in inverse Angstrom."""
    from scipy.special import roots_legendre, spherical_jn
    from ._pcm_lengths import LENGTHS, SIZES

    radius, span = SIZES[card.name]
    eps = card.dielectric
    optical = min(eps, card.smd_refractive_index**2)
    # The substitution k_z = wave tan(theta) removes the half-space kernel.
    t, weights = roots_legendre(order)
    k = np.asarray(wave)[:, None] / np.cos((1+t)*np.pi/4)
    x = k*span
    z = x*x
    small = z < 1.e-4
    dipole = np.empty_like(x)
    dipole[small] = 1-z[small]/20+z[small]**2/840
    dipole[~small] = 6*(1-np.sinc(x[~small]/np.pi))/z[~small]
    y = k*radius
    quad = np.divide(15*spherical_jn(2, y), y*y, out=np.ones_like(y), where=y != 0)
    bulk = optical + (eps-optical)*dipole
    bulk += eps*(LENGTHS[card.name]*k*quad)**2
    inv = (1/bulk) @ (.5*weights)
    return (1-inv)/(1+inv)


def _surface_modes(op):
    """Geometry-only factors, shared across solvent cards with identical cavities."""
    a = np.sqrt(op['A'])
    s = op['S']
    # The single layer has planar multiplier 2 pi/q. Area weighting gives
    # an orthonormal basis without symmetrizing the IEF double layer.
    lam, u = np.linalg.eigh(a[:, None]*s*a)
    if not lam[0] > 0:
        raise ValueError('Spatial screening requires a positive Coulomb layer')
    wave = (2*np.pi/radii.BOHR)/lam
    return a, wave, u


def _screen_surface_modes(op, card, modes):
    """Replace the scalar IEF response in potential coordinates before LU."""
    a, wave, u = modes
    s = op['S']
    f = _spatial_reflection(card, wave)
    # K-S and R, but not S, are proportional to f_epsilon. Apply the same
    # replacement to both; _charges differentiates the resulting energy.
    mix = ((u*(f/op['f_epsilon'])) @ u.T) * a / a[:, None]
    op['K'] = s + mix @ (op['K']-s)
    op['R'] = mix @ op['R']


class PreparedSMD(PreparedIEFPCM):
    """Use mf.SMD(PreparedSMD(mol, 'water')) or embed(ref, env, method).

    Both include the density-independent CDS energy once. As in PySCF SMD,
    kernel(dm) alone is electrostatic. Supply neutral hydroxyl (O,H) indices
    to opt into the directional cavity. quadrupole=True applies a spherical
    Born mapping at 298.15 K, intended for testing low-dipole solvents such
    as 1,4-dioxane. By default resolve surface modes for tabulated pure
    liquids at 298.15 K and use scalar SMD otherwise. Set spatial_response
    to True to require a table entry or False for scalar screening.
    All-electron SWIG only. For analytic nuclear derivatives converge the
    standard cavity with fp32_cache=False, then call env.nuclear_derivatives(mf).
    This includes the mode response, orbital relaxation and CDS term.
    """

    _methods = ('SMD',)

    def __init__(self, mol, solvent='water', *, oh_bonds=(), quadrupole=False,
                 ao_cache_mib=64, fp32_cache=True, spatial_response=None):
        super().__init__(mol, ao_cache_mib=ao_cache_mib, fp32_cache=fp32_cache)
        self.method = 'SMD'
        self._card = _native.solvent_parameters(solvent)
        self._bonds = tuple((i, j) for i, j in oh_bonds)
        self._length = 0.
        from ._pcm_lengths import SIZES
        if spatial_response is None:
            spatial_response = not quadrupole and self._card.name in SIZES
        self._spatial = spatial_response
        if spatial_response:
            if quadrupole:
                raise ValueError('Select either spatial_response or quadrupole, not both')
            if self._card.name not in SIZES:
                raise ValueError(f'No spatial PCM response for {solvent}')
        if quadrupole:
            from ._pcm_lengths import LENGTHS
            if self._card.name not in LENGTHS:
                raise ValueError(f'No quadrupolar length for {solvent}')
            self._length = LENGTHS[self._card.name]
        self.reset()

    @property
    def spatial_response(self):
        """Whether this solvent uses mode-resolved screening."""
        return self._spatial

    def reset(self, mol=None):
        super().reset(mol)
        self._cds = None
        self.eps = self._card.dielectric
        self.atom_radii_bohr, self.atom_offsets_bohr = smd_donor_sector(
            self.mol, self._card, self._bonds)
        if self._length:
            radius = _volume_radius(self.mol.atom_coords() + self.atom_offsets_bohr,
                                    self.atom_radii_bohr) * radii.BOHR
            ratio = self._length / radius
            self.eps *= 1. + 3*ratio**2/(1. + 3*ratio)
        return self

    def build(self, ng=None):
        # Check before _build_surface resets the dielectric from the card.
        if self._spatial and self.eps != self._card.dielectric:
            raise ValueError('Spatial PCM needs the original solvent permittivity')
        return super().build(ng)

    def _prepare_operator(self):
        if self._spatial:
            _screen_surface_modes(self._intermediates, self._card,
                                  _surface_modes(self._intermediates))

    def screening_derivative(self, dm):
        if self._spatial:
            raise ValueError('Spatial PCM is not a scalar dielectric family')
        return super().screening_derivative(dm)

    def get_cds(self):
        """SMD cavitation, dispersion and solvent structure energy in Hartree."""
        if self._cds is None:
            plan = smd_cds_plan(self.mol, probe_radius=self._card.smd_probe_radius)
            self._cds = plan.evaluate(self._card).energy / EV_PER_HARTREE
        return self._cds

    def nuclear_derivatives(self, mf, *, order=2):
        """Return relaxed solution energy, gradient and optional Hessian (a.u.)."""
        from .smd_response import nuclear_derivatives
        if getattr(mf, 'with_solvent', None) is not self:
            raise ValueError('Use the same PreparedSMD object as the converged SCF')
        return nuclear_derivatives(mf, order=order)

    def grad(self, dm):
        """Explicit first derivative, including CDS, for PySCF's gradient hook."""
        from .smd_response import _fixed_density
        from .native_derivatives import smd_cds_derivatives
        return _fixed_density(self, dm, False)[0]+smd_cds_derivatives(self.mol, self._card)[1]

    def hess(self, dm):
        # PySCF's PCM make_h1 assumes a scalar boundary. Do not combine its
        # coupled-perturbed equations with a mode-resolved explicit Hessian.
        raise NotImplementedError('Use env.nuclear_derivatives(mf) for the relaxed SMD Hessian')

    def embedding_kernel(self, dm):
        """Complete solvent functional for explicit density feedback."""
        e, v = self.kernel(dm)
        return e + self.get_cds(), v


@dataclass(frozen=True)
class SMDScanPoint:
    """Solution minus gas, with CDS included once. None marks a direct SCF."""
    solvent: str
    delta_hartree: float
    check_residual_hartree: float | None


def _scan_cavity(reference, plan, rows, check):
    """One AO cache per cavity. Only scalar responses admit interpolation."""
    from .pyscf_embedding import _scalar

    make = plan._dielectric_factory()
    guess = reference.make_rdm1()
    grid = sorted({eps for _, eps, _, card in rows if card is None})
    x = (np.array(grid)-1.)/(np.array(grid)+1.)
    slopes = {}
    results = {}

    def direct(eps, card=None):
        env = make(eps, card)
        mf = reference.PCM(env)
        mf.chkfile = None
        mf.scf_summary = {}
        mf.kernel(dm0=guess.copy())
        if not mf.converged:
            raise RuntimeError(f'Solution SCF failed at epsilon={eps}')
        slope = None
        if card is None and check and len(grid) > 3:
            slope = env.screening_derivative(mf.make_rdm1())
        return _scalar(mf.e_tot-reference.e_tot), slope

    def solve(i):
        eps = grid[i]
        delta, slopes[i] = direct(eps)
        results[eps] = (delta, None)

    def predict(i, j, k):
        y0, y1 = results[grid[i]][0], results[grid[j]][0]
        width = x[j]-x[i]
        t = (x[k]-x[i])/width
        return (y0 + t*t*(3.-2.*t)*(y1-y0)
                + width*t*(1.-t)*((1.-t)*slopes[i]-t*slopes[j]))

    def fill(i, j):
        if j-i < 2:
            return
        # Check a requested point near the interval center, then reuse its
        # exact value and slope on both halves, even when the check passes.
        k = i+1 + np.argmin(abs(x[i+1:j] - .5*(x[i]+x[j])))
        solve(k)
        residual = abs(predict(i, j, k) - results[grid[k]][0])
        for left, right in ((i, k), (k, j)):
            if residual > check:
                fill(left, right)
            else:
                for n in range(left+1, right):
                    results[grid[n]] = (float(predict(left, right, n)), float(residual))

    if not check or len(grid) <= 3:
        for i in range(len(grid)):
            solve(i)
    else:
        solve(0)
        solve(len(grid)-1)
        fill(0, len(grid)-1)
    for _, eps, _, card in rows:
        if card is not None and card.name not in results:
            results[card.name] = direct(eps, card)
    return results


def scan_smd(reference, solvents, *, check_hartree=0., lebedev_order=29,
             ao_cache_mib=64, oh_bonds=(), quadrupole=False, fp32_cache=True,
             spatial_response=None):
    """Energy-only SMD scan from a converged gas HF/KS reference.

    Return SMDScanPoint entries in input order. Use check_hartree=0 for
    direct solution SCFs at every distinct cavity and dielectric. Positive
    values enable adaptive cubic Hermite interpolation on one smooth SCF
    branch. The interior check measures disagreement, not an error bound.
    Interpolation applies only to scalar responses. Each distinct spatial
    solvent is solved directly. No density or field is interpolated.
    """
    from pyscf import scf

    if (not isinstance(reference, (scf.hf.RHF, scf.uhf.UHF))
            or not reference.converged or getattr(reference, 'with_solvent', None) is not None
            or getattr(reference, '_scf', None) is not None or isinstance(reference, lib.SinglePointScanner)):
        raise ValueError('Expected a converged gas HF or KS reference')
    if check_hartree < 0 or not np.isfinite(check_hartree):
        raise ValueError('Expected a finite nonnegative check threshold in Hartree')
    if isinstance(solvents, str):
        raise TypeError('Supply a sequence of solvent names')
    mol = reference.mol
    names = tuple(solvents)
    bonds = tuple(oh_bonds)
    groups = {}
    plans = {}
    output = [None]*len(names)
    for i, name in enumerate(names):
        env = PreparedSMD(mol, name, ao_cache_mib=ao_cache_mib,
                          oh_bonds=bonds, quadrupole=quadrupole,
                          fp32_cache=fp32_cache, spatial_response=spatial_response)
        r, u = env.atom_radii_bohr, env.atom_offsets_bohr
        key = (r.tobytes(), u.tobytes())
        probe = env._card.smd_probe_radius
        if probe not in plans:
            plans[probe] = smd_cds_plan(mol, probe_radius=probe)
        cds = plans[probe].evaluate(env._card).energy / EV_PER_HARTREE
        card = env._card if env.spatial_response else None
        groups.setdefault(key, []).append((i, env.eps, cds, card))

    for (r, u), rows in groups.items():
        plan = PreparedIEFPCM(mol, ao_cache_mib=ao_cache_mib, fp32_cache=fp32_cache,
                              atom_radii_bohr=np.frombuffer(r),
                              atom_offsets_bohr=np.frombuffer(u).reshape(-1, 3))
        plan.lebedev_order = lebedev_order
        electronic = _scan_cavity(reference, plan, rows, check_hartree)
        for i, eps, cds, card in rows:
            delta, residual = electronic[eps if card is None else card.name]
            output[i] = SMDScanPoint(names[i], delta+cds, residual)
    return output


def normal_impedance(epsilon, refractive_index, dipole_span_angstrom):
    """Excess inverse permittivity integrated over a dipole half-span, in bohr."""
    if not (np.isfinite(epsilon) and epsilon >= 1 and
            np.isfinite(refractive_index) and refractive_index >= 1 and
            np.isfinite(dipole_span_angstrom) and dipole_span_angstrom >= 0):
        raise ValueError('Expected finite dielectric and refractive index >=1 and a nonnegative span')
    optical = refractive_index**2
    if epsilon <= optical or dipole_span_angstrom == 0:
        return 0.
    # For a freely oriented rod between two charge centroids, accessibility
    # restricts |cos(theta)| <= x. The normal susceptibility weights cos².
    def excess(x):
        return 1/(optical + (epsilon-optical)*x**3) - 1/epsilon

    return 0.5*dipole_span_angstrom/radii.BOHR * integrate.quad(excess, 0., 1.)[0]


class LayerIEFPCM(PreparedIEFPCM):
    """IEF-PCM with an opt-in finite-dipole normal interfacial impedance.

    Set eps to the static permittivity. The refractive index and charge-centroid
    separation belong to the pure solvent. This is a ground-state approximation,
    not a nuclear-derivative implementation. Reset after parameter changes.
    """
    _keys = PreparedIEFPCM._keys | {'refractive_index', 'dipole_span_angstrom'}

    def __init__(self, mol, *, refractive_index, dipole_span_angstrom,
                 ao_cache_mib=64, exterior_mesh=None, atom_radii_bohr=None,
                 atom_offsets_bohr=None, fp32_cache=True):
        super().__init__(mol, ao_cache_mib=ao_cache_mib, fp32_cache=fp32_cache,
                         exterior_mesh=exterior_mesh,
                         atom_radii_bohr=atom_radii_bohr, atom_offsets_bohr=atom_offsets_bohr)
        self.refractive_index = refractive_index
        self.dipole_span_angstrom = dipole_span_angstrom

    def _prepare_operator(self):
        p = self._intermediates
        ell = normal_impedance(self.eps, self.refractive_index, self.dipole_span_angstrom)
        if ell:
            # q = K^-1 R (v + B q), so the same LU and adjoint kernels
            # apply to K - R B. B is diagonal, including area normalization.
            if np.any(p['A'] <= 0):
                raise ValueError('LayerIEFPCM requires a positive surface quadrature')
            b = 4*np.pi*ell/((1-1/self.eps)**2 * p['A'])
            p['K'] -= p['R'] * b
        self._layer = (self.refractive_index, self.dipole_span_angstrom)

    def _ensure(self):
        super()._ensure()
        if self._layer != (self.refractive_index, self.dipole_span_angstrom):
            raise ValueError('Changed solvent layer: reset and rebuild the surface')

    def grad(self, dm):
        raise NotImplementedError('LayerIEFPCM has no nuclear-gradient implementation')

    def hess(self, dm):
        raise NotImplementedError('LayerIEFPCM has no nuclear-Hessian implementation')
