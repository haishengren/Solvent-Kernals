"""Optional PySCF integration regression. Run with the built extension on PYTHONPATH."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
from importlib.util import find_spec
if find_spec('pyscf') is None or find_spec('numpy') is None:
    print('PySCF integration test needs the optional pyscf and numpy packages.')
    raise SystemExit(77)
import numpy as np
from pyscf import gto, scf
from pyscf.solvent import pcm
from solventkernals.pyscf_surface import SurfaceCPCM, PreparedIEFPCM, LayerIEFPCM, normal_impedance
from solventkernals.pcm_exterior import ExteriorMesh, exterior_energy


def check_compact(mol, d, batch):
    from solventkernals.pyscf_surface import PreparedSMD
    from libsolvent import _native

    # A partial cache must include the overlap, two owner indices per pair,
    # and unit atom maps in its byte count. Stream the untouched columns.
    for cls in (SurfaceCPCM, PreparedIEFPCM, PreparedSMD):
        full = cls(mol, fp32_cache=False).build(ng=50)
        e, v = full.kernel(d)
        rng = np.random.default_rng(707)
        q = rng.normal(size=(2, len(full.surface['area'])))
        for cap in (0., .023, 2.):
            trial = cls(mol, ao_cache_mib=cap).build(ng=50)
            ao = trial._ao
            assert ao.cache_bytes <= int(cap*1024**2)
            if cap == 0:
                assert ao._compact is None and not ao.cached_points
            else:
                assert ao._compact.residual.dtype == np.float32
                assert ao.cache_bytes == 16*ao._pairs + ao.cached_points*(4*ao._pairs+8*mol.natm)
                assert (ao.cached_points < ao._size) == (cap == .023)
            ao._block = 7
            # Non-symmetric densities exercise both packed off-diagonal terms.
            a, b = trial._get_v(batch), trial._get_vmat(q)
            np.testing.assert_allclose(np.einsum('aij,aij->a',batch,b),
                                       -np.einsum('ap,ap->a',q,a), atol=3.e-12, rtol=0.)
            np.testing.assert_allclose(a,full._get_v(batch),atol=2.e-7,rtol=0.)
            delta = batch[0]+batch[0].T
            ec, vc = trial.kernel(d)
            np.testing.assert_allclose(ec,e,atol=2.e-9,rtol=0.)
            np.testing.assert_allclose(vc,v,atol=2.e-8,rtol=0.)
            step = 1.e-5
            ep, vp = trial.kernel(d+step*delta)
            em, vm = trial.kernel(d-step*delta)
            np.testing.assert_allclose((ep-em)/(2*step),np.sum(delta*vc),atol=2.e-9,rtol=0.)
            np.testing.assert_allclose((vp-vm)/(2*step),trial._B_dot_x(delta),atol=1.e-7,rtol=0.)
        if cls is PreparedIEFPCM:
            family = list(trial.iter_dielectrics([2., 8.]))
            assert family[0]._ao is family[1]._ao and family[0]._ao._compact is not None
            with np.testing.assert_raises(NotImplementedError):
                trial.grad(d)
            with np.testing.assert_raises(NotImplementedError):
                trial.hess(d)
        trial.reset(mol)
        assert trial._ao is None
    fresh = PreparedIEFPCM(mol, fp32_cache=True)
    with np.testing.assert_raises(NotImplementedError):
        fresh.grad(d)
    with np.testing.assert_raises(NotImplementedError):
        fresh.hess(d)
    # Non-aligned rows, including a 4 + 2 + 1 RHS batch.
    a = rng.normal(size=(133, 19)).astype('f')
    for transpose, x in [(True, a), (False, a.T)]:
        for count in (1, 2, 4, 7):
            b = rng.normal(size=(count, x.shape[0]))
            np.testing.assert_allclose(_native._pcm_ao_product(a,b,transpose), b @ x.astype('d'),
                                       atol=2.e-13,rtol=0.)
        with np.testing.assert_raises(ValueError):
            _native._pcm_ao_product(a,b[:,:-1],transpose)


def check_ief(mol, d, batch):
    for eps in (1., 2., 78.355, np.inf):
        ref = pcm.PCM(mol)
        ref.method = 'IEF-PCM'
        ref.eps = eps
        ref.build(ng=50)
        e, v = ref._get_vind(d)
        for budget in (0, .08, 2):
            op = PreparedIEFPCM(mol, ao_cache_mib=budget, fp32_cache=False)
            op.eps = eps
            op.build(ng=50)
            if budget == .08:
                assert 0 < op._ao.cached_points < len(op.surface["grid_coords"])
                assert op._ao.integrals.nbytes <= budget*1024**2
                op._ao._block = 13  # exercise repeated blocks and last partial slice
            lu = op._lu
            for dm in (d, np.stack([.4*d, .6*d])):
                energy, potential = op._get_vind(dm)
                np.testing.assert_allclose(energy, e, atol=2e-12, rtol=0)
                np.testing.assert_allclose(potential, v, atol=2e-11, rtol=0)
            np.testing.assert_allclose(op._B_dot_x(batch), ref._B_dot_x(batch), atol=2e-10, rtol=0)
            delta = batch[0] + batch[0].T
            fd = (op.kernel(d+1e-5*delta)[0] - op.kernel(d-1e-5*delta)[0])/2e-5
            np.testing.assert_allclose(fd, np.sum(delta*potential), atol=1e-9, rtol=0)
            assert op._lu is lu
            op.eps = 5.
            with np.testing.assert_raises(ValueError):
                op.kernel(d)
            op.reset(mol)
            assert op._lu is None and op._ao is None


def check_dielectric_family(mol, dm, batch):
    table = 1.2*pcm.modified_Bondi
    lengths = table[mol.atom_charges()]
    delta = np.zeros((mol.natm, 3))
    delta[1] = [.13, .02, -.01]
    cases = [1., np.nextafter(1., 2.), 2., 35.92, np.inf, 2.]
    for sites in (False, True):
        def plan(explicit=sites):
            if explicit:
                env = PreparedIEFPCM(mol, atom_radii_bohr=lengths,
                                     atom_offsets_bohr=delta, ao_cache_mib=.05)
            else:
                env = PreparedIEFPCM(mol)
                env.radii_table = table
            env.lebedev_order = 17
            return env

        src = plan()
        initial = src.kernel(dm)[0]
        lu = src._lu
        family = list(src.iter_dielectrics(cases))
        assert len(family) == len(cases)
        assert all(env._ao is family[0]._ao and env._ao is not src._ao for env in family)
        assert all(env.e is None and env.v is None and env._dm is None for env in family)
        for eps, env in zip(cases, family, strict=True):
            assert env.eps == eps
            ref = plan()
            ref.eps = eps
            e, v = ref.kernel(dm)
            trial, field = env.kernel(dm)
            np.testing.assert_allclose(trial, e, rtol=0, atol=2.e-12)
            np.testing.assert_allclose(field, v, rtol=0, atol=2.e-11)
            np.testing.assert_allclose(env._B_dot_x(batch), ref._B_dot_x(batch),
                                       rtol=0, atol=1.e-10)
        assert src.e == initial and src._lu is lu
        q = family[2]._intermediates['q'].copy()
        family[-1].kernel(.9*dm)
        family[-1].reset()
        np.testing.assert_array_equal(q, family[2]._intermediates['q'])
        if sites:
            family[-1].atom_radii_bohr[0] += .1
            np.testing.assert_array_equal(family[2].atom_radii_bohr, lengths)
        assert not list(src.iter_dielectrics([]))
        for bad in (.99, np.nan, -np.inf):
            with np.testing.assert_raises(ValueError):
                next(src.iter_dielectrics([2., bad]))
        src.frozen = True
        with np.testing.assert_raises(ValueError):
            next(src.iter_dielectrics([2.]))


def check_offsets(mol, dm, batch):
    from libsolvent import _native

    offset = np.array([[.03, .02, 0.], [-.14, .03, -.07], [.14, -.03, -.07]])
    table = pcm.modified_Bondi*1.2
    r = table[mol.atom_charges()]
    trial = PreparedIEFPCM(mol, atom_radii_bohr=r, atom_offsets_bohr=offset)
    trial.lebedev_order = 17
    trial.eps = 4.5
    trial.build()
    # Only the grid follows the displaced centers. Rebuild it independently
    # on a translated-atom copy but compute the ESP with the original nuclei.
    x = mol.atom_coords()
    dummy = mol.set_geom_(x+offset, unit='Bohr', inplace=False)
    grid = pcm.gen_surface(dummy, ng=110, rad=table)
    for key in ('grid_coords', 'area', 'norm_vec', 'charge_exp'):
        np.testing.assert_allclose(trial.surface[key], grid[key], atol=1.e-13, rtol=0)
    d, s = pcm.get_D_S(grid, with_S=True, with_D=True)
    for k, expected in [('S',s), ('D',d)]:
        np.testing.assert_allclose(trial._intermediates[k], expected, atol=1.e-12, rtol=1.e-12)
    probes = gto.fakemol_for_charges(grid['grid_coords'], expnt=grid['charge_exp']**2)
    nuclear = mol.atom_charges() @ gto.mole.intor_cross(
        'int2c2e', gto.fakemol_for_charges(x), probes)
    np.testing.assert_allclose(trial.v_grids_n, nuclear, atol=1.e-13, rtol=0)
    np.testing.assert_array_equal(mol.atom_coords(), x)
    delta = batch[0]+batch[0].T
    h = 1.e-5
    e, f = trial.kernel(dm)
    ep, fp = trial.kernel(dm+h*delta)
    em, fm = trial.kernel(dm-h*delta)
    np.testing.assert_allclose((ep-em)/(2*h), np.sum(f*delta), atol=2.e-9, rtol=0)
    np.testing.assert_allclose((fp-fm)/(2*h), trial._B_dot_x(delta), atol=2.e-9, rtol=0)
    offset[0,0] += .03
    with np.testing.assert_raises(ValueError):
        trial.kernel(dm)
    trial.reset()
    assert abs(trial.kernel(dm)[0]-e)>1.e-8
    for bad in (np.zeros((3,2)), np.full_like(offset, np.nan), np.full_like(offset, 10.)):
        with np.testing.assert_raises(ValueError):
            PreparedIEFPCM(mol, atom_radii_bohr=r, atom_offsets_bohr=bad).build()
    with np.testing.assert_raises(ValueError):
        PreparedIEFPCM(mol, atom_offsets_bohr=offset).build()
    # Exact Gaussian coincidence limit; no 0/0 or nonzero normal derivative.
    zero = np.zeros((2,3))
    normal = np.eye(3)[:2]
    a, b = _native._swig_layers(zero, normal, [2.,2.], [.5,1.], [3.,3.])
    scale = 2.*np.sqrt(2./np.pi)
    np.testing.assert_allclose(a, -scale*np.eye(2)/6., atol=1.e-15)
    np.testing.assert_allclose(b, scale*np.array([[2.,1.],[1.,1.]]), atol=1.e-15)
    for w in ([0.,1.],[.2],[np.nan,1.]):
        with np.testing.assert_raises(ValueError):
            _native._swig_layers(zero, normal, [2.,2.], w, [3.,3.])


def check_cds_plan(mol):
    from solventkernals.pyscf_surface import smd_cds_plan
    import solventkernals as sk

    s = sk.solvent_parameters("water")
    trial = smd_cds_plan(mol).evaluate(s)
    ref = sk.solvate_cpu(mol.atom_coords(unit='Angstrom'), [0.]*mol.natm,
                         atomic_numbers=mol.atom_charges(), model="smd")
    np.testing.assert_allclose(trial.energy, ref.energy, atol=1.e-12, rtol=0)
    na = gto.M(atom='Na 0 0 0', charge=1, basis='lanl2dz', ecp='lanl2dz', verbose=0)
    assert na.atom_charge(0) != 11
    native = sk.SmdCdsPlan(sk.Molecule([sk.Atom(11, 0., 1.5, sk.Vec3(0., 0., 0.))]))
    np.testing.assert_allclose(smd_cds_plan(na).area, native.area, atol=1.e-12, rtol=0)
    ghost = gto.M(atom='ghost:O 0 0 0', basis='sto-3g', verbose=0)
    with np.testing.assert_raises(ValueError):
        smd_cds_plan(ghost)


def check_screening(mol):
    from solventkernals.pyscf_surface import PreparedSMD, scan_smd

    ref = scf.RHF(mol).run(conv_tol=1.e-12)
    e0, d0 = ref.e_tot, ref.make_rdm1()
    h = 1.e-4
    for f in (0., .4, 1.):
        xs = [f, f+h, f+2*h] if f == 0 else [f, f-h, f-2*h]
        values = [np.inf if x == 1 else (1+x)/(1-x) for x in xs]
        src = PreparedIEFPCM(mol)
        src.lebedev_order = 17
        energies = []
        for env in src.iter_dielectrics(values):
            mf = ref.PCM(env).run(dm0=d0)
            assert mf.converged
            if not energies:
                slope = env.screening_derivative(mf.make_rdm1())
            energies.append(mf.e_tot)
        fd = np.dot([-3, 4, -1], energies)/(2*(xs[1]-xs[0]))
        np.testing.assert_allclose(slope, fd, rtol=0, atol=1.e-7)

    names = ['water', 'n-hexane', 'diethyl ether', 'benzene', 'toluene',
             '1,4-dioxane', 'acetone', 'water', 'carbon tetrachloride']
    def run(check, **kw):
        kw.setdefault('fp32_cache', False)
        return scan_smd(ref, names, check_hartree=check, lebedev_order=17,
                        spatial_response=False, **kw)

    exact = run(0)
    compact = run(0, fp32_cache=True)
    np.testing.assert_allclose([p.delta_hartree for p in compact],
                               [p.delta_hartree for p in exact],atol=2.e-9,rtol=0.)
    approx = run(1.e-5)
    assert any(p.check_residual_hartree is not None for p in approx)
    assert exact[0] == exact[-2] == approx[0]
    for name, p, q in zip(names, exact, approx, strict=True):
        assert p.solvent == q.solvent == name and p.check_residual_hartree is None
        env = PreparedSMD(mol, name, spatial_response=False, fp32_cache=False)
        env.lebedev_order = 17
        mf = ref.SMD(env).run(dm0=d0)
        assert mf.converged
        np.testing.assert_allclose(p.delta_hartree, mf.e_tot-e0, atol=1.e-10, rtol=0)
        np.testing.assert_allclose(p.delta_hartree, q.delta_hartree, atol=1.e-5, rtol=0)
    from unittest.mock import patch
    from solventkernals import pyscf_surface as surface
    with patch.object(surface, 'FixedGeometryAO', wraps=surface.FixedGeometryAO) as cache, \
         patch.object(surface, '_surface_modes', wraps=surface._surface_modes) as modes:
        auto = scan_smd(ref, ['dmso', 'benzene', 'dmso'], lebedev_order=11)
        assert auto[0] == auto[2]
        assert cache.call_count == modes.call_count == 1
    auto += scan_smd(ref, ['1-decanol'], lebedev_order=11)
    for point, supported in zip(auto, (True, True, True, False), strict=True):
        env = PreparedSMD(mol, point.solvent)
        assert env.spatial_response is supported and env.fp32_cache
        env.lebedev_order = 11
        mf = ref.SMD(env).run(dm0=d0)
        np.testing.assert_allclose(point.delta_hartree, mf.e_tot-e0, atol=1.e-10, rtol=0)
    shifted = run(0, quadrupole=True, oh_bonds=[(0, 1)])
    env = PreparedSMD(mol, names[5], quadrupole=True, fp32_cache=False, oh_bonds=[(0, 1)])
    env.lebedev_order = 17
    np.testing.assert_allclose(shifted[5].delta_hartree, ref.SMD(env).run(dm0=d0).e_tot-e0,
                               atol=1.e-10, rtol=0)
    np.testing.assert_array_equal(d0, ref.make_rdm1())
    assert ref.e_tot == e0 and scan_smd(ref, [], check_hartree=0) == []
    for bad in (np.nan, -1., np.inf):
        with np.testing.assert_raises(ValueError):
            run(bad)
    with np.testing.assert_raises(ValueError):
        scan_smd(mf, names, check_hartree=0)


def check_quadrupole():
    from solventkernals.pyscf_surface import _volume_radius, PreparedSMD
    from solventkernals._pcm_lengths import LENGTHS
    from pyscf.data import radii
    import solventkernals as sk

    # Isolated, disjoint and contained spheres give exact power-cell volumes.
    x = np.array([[0., 0., 0.], [5., 0., 0.]])
    np.testing.assert_allclose(_volume_radius(x, np.array([1., 2.])), np.cbrt(9.))
    x[1, 0] = .25
    np.testing.assert_allclose(_volume_radius(x, np.array([1., 2.])), 2.)
    mol = gto.M(atom="He 0 0 0", basis="sto-3g", verbose=0)
    name = "1,4-dioxane"
    p = PreparedSMD(mol, name, quadrupole=True)
    R = p.atom_radii_bohr[0]*radii.BOHR
    L = LENGTHS[name]
    eps = sk.solvent_parameters(name).dielectric
    np.testing.assert_allclose(eps/p.eps, (R**2+3*L*R)/(R**2+3*L*R+3*L**2))
    assert PreparedSMD(mol, name).eps == eps
    with np.testing.assert_raises(ValueError):
        PreparedSMD(mol, "1-decanol", quadrupole=True)


def check_spatial(mol, d, x):
    from solventkernals.pyscf_surface import PreparedSMD, _spatial_reflection
    from solventkernals._pcm_lengths import LENGTHS, SIZES
    import solventkernals as sk

    assert SIZES.keys() == LENGTHS.keys()
    for name in SIZES:
        card = sk.solvent_parameters(name)
        value = _spatial_reflection(card, [0., .25, 1., 10.])
        assert np.all((value > 0) & (value < 1))
        np.testing.assert_allclose(value[0], (card.dielectric-1)/(card.dielectric+1))
    with np.testing.assert_raises(ValueError):
        PreparedSMD(mol, '1-decanol', spatial_response=True)
    with np.testing.assert_raises(ValueError):
        PreparedSMD(mol, 'water', spatial_response=True, quadrupole=True)

    name = '1,4-dioxane'
    p = PreparedSMD(mol, name, spatial_response=True, fp32_cache=False).build(ng=50)
    baseline = PreparedSMD(mol, name, spatial_response=False, fp32_cache=False).build(ng=50)
    e, v = p.kernel(d)
    assert abs(e-baseline.kernel(d)[0]) > 1.e-6
    assert p.get_cds() == baseline.get_cds()
    with np.testing.assert_raises(ValueError):
        p.screening_derivative(d)
    step = 1.e-5
    ep, vp = p.kernel(d + step*x)
    em, vm = p.kernel(d - step*x)
    np.testing.assert_allclose((ep-em)/(2*step), np.sum(v*x), atol=2.e-9, rtol=0)
    np.testing.assert_allclose((vp-vm)/(2*step), p._B_dot_x(x), atol=1.e-7, rtol=0)
    p.reset(mol)
    p.fp32_cache = True
    p.build(ng=50)
    np.testing.assert_allclose(p.kernel(d)[0], e, atol=1.e-9, rtol=0)
    p.reset(mol)
    p.eps = 2.
    with np.testing.assert_raises(ValueError):
        p.build(ng=50)


def check_donor():
    import solventkernals as sk
    from pyscf.solvent import smd
    from solventkernals.pyscf_surface import smd_donor_radii, smd_donor_sector

    # Formic acid: the carbonyl and donor share Z but not the local constraint.
    m = gto.M(atom='C 0 0 0; O 1.22 0 0; O -.70 1.12 0; H -.20 1.95 0; H -.55 -.94 0',
              basis='sto-3g', verbose=0)
    v = smd.smd_radii(0.)[m.atom_charges()]
    r = smd_donor_radii(m, 0., [(2, 3)])
    assert np.flatnonzero(v != r).tolist() == [2]
    assert abs(r[2]-r[3]-np.linalg.norm(m.atom_coords()[2]-m.atom_coords()[3])) < 1.e-12
    np.testing.assert_array_equal(smd_donor_radii(m, .82, [(2, 3)]),
                                  smd.smd_radii(.82)[m.atom_charges()])
    np.testing.assert_array_equal(smd_donor_radii(m, 0., []), v)
    for bonds in ([(-1, 3)], [(2, 0)], [(3, 2)], [(2, 3), (1, 3)], [(2, 5)]):
        with np.testing.assert_raises(ValueError):
            smd_donor_radii(m, .1, bonds)
    with np.testing.assert_raises(ValueError):
        smd_donor_radii(m, np.nan, [(2, 3)])

    for name in ('n-hexane', 'water', 'dichloromethane'):
        solvent = sk.solvent_parameters(name)
        r, u = smd_donor_sector(m, solvent, [(2, 3)])
        np.testing.assert_array_equal(r, smd.smd_radii(solvent.smd_hbond_acidity)[m.atom_charges()])
        assert not u.any()
    # Chlorobenzene has R_front - R_H = 0.968 Angstrom. Straddle tangency.
    weak = sk.solvent_parameters('chlorobenzene')
    x = m.atom_coords(unit='Angstrom')
    for length in (.967, .969):
        x[3] = x[2] + [0., 0., length]
        test = m.set_geom_(x, unit='Angstrom', inplace=False)
        r, u = smd_donor_sector(test, weak, [(2, 3)])
        assert (r[2] < v[2]) == (length > .968)
        assert u.any() == (length > .968)
    solvent = sk.solvent_parameters('dimethylformamide')
    r, u = smd_donor_sector(m, solvent, [(2, 3)])
    assert np.flatnonzero(v != r).tolist() == [2] and 0 < r[2] < v[2]
    assert not u[[0, 1, 3, 4]].any()
    dx = m.atom_coords()[3] - m.atom_coords()[2]
    d = np.linalg.norm(dx)
    np.testing.assert_allclose(u[2] - r[2]*dx/d, -v[2]*dx/d, atol=1.e-13)
    front = smd.smd_radii(solvent.smd_hbond_basicity)[8]
    cos_theta = (d*d + front*front - v[3]**2)/(2*d*front)
    np.testing.assert_allclose(v[2]**3 - r[2]**3, (1-cos_theta)/2*(v[2]**3-front**3))
    with np.testing.assert_raises(ValueError):
        smd_donor_sector(m, solvent, [(2, 3), (1, 3)])
    solvent.smd_hbond_basicity = np.nan
    with np.testing.assert_raises(ValueError):
        smd_donor_sector(m, solvent, [(2, 3)])


def check_atomic(mol, dm, batch):
    table = pcm.modified_Bondi*1.2
    lengths = table[mol.atom_charges()].copy()
    for eps in (1., 4.5, np.inf):
        ref = PreparedIEFPCM(mol, fp32_cache=False)
        ref.radii_table = table
        trial = PreparedIEFPCM(mol, atom_radii_bohr=lengths, ao_cache_mib=.04, fp32_cache=False)
        for env in (ref, trial):
            env.eps = eps
            env.build(ng=110)
        for key in ('grid_coords', 'charge_exp', 'area', 'norm_vec', 'switch_fun'):
            np.testing.assert_allclose(trial.surface[key], ref.surface[key], atol=1.e-13, rtol=0)
        e0, f0 = ref.kernel(dm)
        e, f = trial.kernel(dm)
        np.testing.assert_allclose(e, e0, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(f, f0, atol=1.e-11, rtol=0)
        np.testing.assert_allclose(trial._B_dot_x(batch), ref._B_dot_x(batch), atol=1.e-10, rtol=0)
    lengths[1] += .3
    with np.testing.assert_raises(ValueError):
        trial.kernel(dm)
    trial.reset()
    trial.lebedev_order = 17
    e, f = trial.kernel(dm)
    assert abs(e-e0) > 1.e-6
    for r, (first, last) in zip(lengths, trial.surface['gslice_by_atom'], strict=True):
        assert last > first
        np.testing.assert_allclose(trial.surface['R_vdw'][first:last], r, atol=1.e-14, rtol=0)
    delta = batch[0] + batch[0].T
    h = 1.e-5
    ep, fp = trial.kernel(dm+h*delta)
    em, fm = trial.kernel(dm-h*delta)
    np.testing.assert_allclose((ep-em)/(2*h), np.sum(delta*f), atol=2.e-9, rtol=0)
    np.testing.assert_allclose((fp-fm)/(2*h), trial._B_dot_x(delta), atol=2.e-9, rtol=0)
    for func in (trial.grad, trial.hess):
        with np.testing.assert_raises(NotImplementedError):
            func(dm)
    for bad in ([1., 1.], [1., 0., 2.], [np.nan, 2., 2.]):
        with np.testing.assert_raises(ValueError):
            PreparedIEFPCM(mol, atom_radii_bohr=bad).build(ng=50)
    for option, value in (('radii_table', table), ('exterior_mesh', ExteriorMesh()),
                          ('surface_discretization_method', 'ISWIG')):
        env = PreparedIEFPCM(mol, atom_radii_bohr=lengths)
        setattr(env, option, value)
        with np.testing.assert_raises(ValueError):
            env.build(ng=50)


def check_layer(mol, dm, delta):
    assert normal_impedance(1.9, 1.4, 1.) == normal_impedance(20., 1.3, 0.) == 0.
    for args in ((.9, 1.3, .5), (2., np.nan, .5), (2., 1.3, -1.)):
        with np.testing.assert_raises(ValueError):
            normal_impedance(*args)
    ref = PreparedIEFPCM(mol)
    op = LayerIEFPCM(mol, refractive_index=1.33, dipole_span_angstrom=.6)
    for p in (ref, op):
        p.eps = 78.
        p.build(ng=50)
    e, v = op.kernel(dm)
    assert ref.kernel(dm)[0] < e < 0.
    r = ref._intermediates['R']
    k = ref._intermediates['K']
    b = 4*np.pi*normal_impedance(78., 1.33, .6)/((1-1/78.)**2 * ref._intermediates['A'])
    q = op._intermediates['q']
    np.testing.assert_allclose(k @ q, r @ (op._intermediates['v_grids'] + b*q), atol=1e-11)
    h = 1e-5
    ep, vp = op.kernel(dm+h*delta)
    em, vm = op.kernel(dm-h*delta)
    np.testing.assert_allclose((ep-em)/(2*h), np.sum(v*delta), rtol=0, atol=1e-9)
    np.testing.assert_allclose((vp-vm)/(2*h), op._B_dot_x(delta), rtol=0, atol=1e-9)
    op.dipole_span_angstrom = 0.
    with np.testing.assert_raises(ValueError):
        op.kernel(dm)
    op.reset()
    op.build(ng=50)
    np.testing.assert_allclose(op.kernel(dm)[0], ref.kernel(dm)[0], atol=1e-13)
    for f in (op.grad, op.hess):
        with np.testing.assert_raises(NotImplementedError):
            f(dm)


def check_volume(mol, dm, batch):
    mesh = ExteriorMesh(angular_order=11, step_bohr=0.2, depth_bohr=6.5)
    # A deliberately nonuniform cavity and partly buried spheres exercise
    # the clipped first moments independently of the forward AO contraction.
    table = pcm.modified_Bondi.copy()
    table[1] = 1.9
    table[8] = 2.7
    scalar = exterior_energy(mol, dm, table, 35., angular_order=11,
                             step_bohr=.2, depth_bohr=6.5)
    delta = batch[0] + batch[0].T
    for cls, kw in ((PreparedIEFPCM, {}),
                    (LayerIEFPCM, dict(refractive_index=1.4, dipole_span_angstrom=.65))):
        p = cls(mol, exterior_mesh=mesh, **kw)
        ref = cls(mol, **kw)
        for env in (p, ref):
            env.radii_table = table
            env.eps = 35.
            env.build(ng=50)
        e, v = p.kernel(dm)
        e0, v0 = ref.kernel(dm)
        assert scalar.shell_hartree < -1.e-5
        np.testing.assert_allclose(e-e0, scalar.shell_hartree, atol=1.e-13, rtol=0)
        np.testing.assert_allclose((v-v0)*dm, (v-v0).T*dm, atol=1.e-13, rtol=0)
        np.testing.assert_allclose(np.sum((v-v0)*dm), 2*(e-e0), atol=1.e-12, rtol=0)
        np.testing.assert_allclose(p.kernel(np.stack([.4*dm,.6*dm]))[1], v, atol=1.e-12)
        np.testing.assert_allclose(p._B_dot_x(batch)[0], p._B_dot_x(batch[0]), atol=1.e-12)
        h = 1.e-5
        ep, vp = p.kernel(dm+h*delta)
        em, vm = p.kernel(dm-h*delta)
        np.testing.assert_allclose((ep-em)/(2*h), np.sum(v*delta), atol=1.e-9, rtol=0)
        np.testing.assert_allclose((vp-vm)/(2*h), p._B_dot_x(delta), atol=1.e-9, rtol=0)
        for fun in (p.grad,p.hess):
            with np.testing.assert_raises(NotImplementedError):
                fun(dm)
        p.exterior_mesh = None
        with np.testing.assert_raises(ValueError):
            p.kernel(dm)
        p.reset()
        assert p._volume is None
        p.build(ng=50)
        np.testing.assert_allclose(p.kernel(dm)[0], e0, atol=1.e-13, rtol=0)
    assert not np.any(mesh.build(mol, table, 1.))
    with np.testing.assert_raises(ValueError):
        ExteriorMesh(step_bohr=0.).build(mol,table,35.)


def check_exterior():
    from scipy.integrate import quad
    from math import erfc, sqrt, exp, pi
    # Single normalized Gaussian orbital: the dual solutions are both radial.
    m = gto.M(atom='H 0 0 0', basis={'H': [[0, [.25, 1.]]]}, spin=1, verbose=0)
    def outside(r):
        return erfc(r/sqrt(2)) + sqrt(2/pi)*r*exp(-r*r/2)
    # The grounded exterior also decays at infinity. For a neutral,
    # concentric Gaussian Gauss' law gives the full dielectric work; the
    # boundary-only response is that of a constant-potential sphere.
    full = -.45 * quad(lambda r: (outside(r)/r)**2, 2., np.inf)[0]
    surface = -.45 * erfc(2./sqrt(2))**2 / 2.
    exact = full - surface
    a = exterior_energy(m, np.eye(1), [0, 2], 10, angular_order=7, step_bohr=.03125)
    np.testing.assert_allclose(a.escaped_electrons, outside(2.), rtol=1e-4)
    np.testing.assert_allclose(a.shell_hartree, exact, rtol=6e-4, atol=0)
    np.testing.assert_allclose(a.flux_hartree, full, rtol=5e-4, atol=0)
    assert abs(surface + a.shell_hartree - full) < 1.e-3 * abs(exact)
    assert a.flux_hartree < exact < a.shell_hartree
    for dm, radius in ((-np.eye(1), 2), (np.eye(2), 2), (np.eye(1), 0)):
        with np.testing.assert_raises(ValueError):
            exterior_energy(m, dm, [0, radius], 10)


def check_refinement(mol):
    from pyscf import lib
    from solventkernals.pyscf_embedding import _coulomb_projection

    d = scf.RHF(mol).run().make_rdm1()
    spins = np.stack([.4*d, .6*d])
    offsets = np.zeros((mol.natm, 3))
    offsets[1] = [.1, 0., .04]
    lengths = 1.2*pcm.modified_Bondi[mol.atom_charges()]
    lengths[1] += .2
    for eps in (1., 2., 35.92, np.inf):
        options = {} if eps <= 2 else dict(atom_radii_bohr=lengths, atom_offsets_bohr=offsets)
        coarse, fine = [PreparedIEFPCM(mol, **options) for _ in range(2)]
        coarse.eps = fine.eps = eps
        coarse.build(ng=50)
        fine.lebedev_order = 17
        ec, vc = coarse.kernel(d)
        ef = fine.kernel(d)[0]
        original = (coarse._intermediates['q'].copy(), vc.copy())
        r = coarse.refine_energy(spins, 17)
        assert r.coarse_points == len(coarse.surface['area'])
        assert r.fine_points == len(fine.surface['area'])
        assert r.relative_residual < 1.e-9
        np.testing.assert_allclose([r.coarse_hartree, r.fine_hartree, r.delta_hartree],
                                   [ec, ef, ef-ec], rtol=0, atol=2.e-10)
        # Use another density so overwriting the SCF state would be visible.
        alt = d.copy()
        alt[0, 0] += .01
        alt[1, 1] -= .01
        aux = 'def2-universal-jkfit'
        ri = coarse.refine_energy(alt, 17, auxbasis=aux)
        assert np.isfinite(ri.delta_hartree) and ri.relative_residual < 1.e-9
        assert coarse.e == ec
        np.testing.assert_array_equal(coarse._intermediates['q'], original[0])
        np.testing.assert_array_equal(coarse.v, original[1])
    packed = lib.pack_tril(2*d - np.diag(d.diagonal()))
    _, full = _coulomb_projection(mol, aux)
    _, single = _coulomb_projection(mol, aux, packed=packed)
    np.testing.assert_allclose(single, full @ packed, atol=2.e-9, rtol=1.e-9)
    for dm, order, tol in [(d, 11, 1.e-9), (d, 18, 1.e-9), (d, 17, 0.),
                           (d*2, 17, 1.e-9), (d[None], 17, 1.e-9)]:
        with np.testing.assert_raises(ValueError):
            coarse.refine_energy(dm, order, rtol=tol)
    with np.testing.assert_raises(ValueError):
        LayerIEFPCM(mol, refractive_index=1.33, dipole_span_angstrom=1.).refine_energy(d, 17)


def check_cpcm_fast_path():
    from solventkernals.pyscf_surface import FixedGeometryAO
    for cart in (False, True):
        m = gto.M(atom='O 0 0 0; H 0.76 0 0.59; H -0.76 0 0.59',
                  basis='6-31g', cart=cart, verbose=0)
        op = SurfaceCPCM(m).build(ng=110)
        assert op._factor is not None and op._ao._sp is not None
        assert op._factor.flags.c_contiguous and op._factor.dtype == np.float64
        # Include a probe at an AO center and a distant probe, in addition
        # to the molecular surface. Compare before FP32 residual packing.
        probes = dict(grid_coords=np.vstack((m.atom_coords(), [[50,2,-1]], op.surface['grid_coords'])),
                      charge_exp=np.r_[.25, .5, 2., 3., op.surface['charge_exp']])
        base = FixedGeometryAO(m,probes,0)
        fast = FixedGeometryAO(m,probes,0,sp_integrals=True)
        np.testing.assert_allclose(fast._map(slice(None)),base._map(slice(None)),
                                   atol=1.e-13,rtol=1.e-13)
        cg = SurfaceCPCM(m,factor_mib=0).build(ng=110)
        assert cg._factor is None
        d = scf.RHF(m).get_init_guess()
        for dm in (d, .97*d, d):
            e0, v0 = cg.kernel(dm)
            e, v = op.kernel(dm)
            assert op.last_response.relative_residual <= op.relative_tolerance
            np.testing.assert_allclose(e,e0,atol=1.e-11,rtol=0.)
            np.testing.assert_allclose(v,v0,atol=1.e-10,rtol=0.)
        op.reset()
        assert op._factor is None
        op.factor_mib = .001
        assert op.build(ng=110)._factor is None
        with np.testing.assert_raises(ValueError):
            SurfaceCPCM(m, factor_mib=-1).build(ng=50)


def check_compact_cpcm():
    from scipy.special import erf
    from scipy.spatial.distance import cdist
    from pyscf.dft.gen_grid import MakeAngularGrid

    for basis in ('6-31g', '6-31g*'):
        m = gto.M(atom='O 0 0 0; H 0.76 0 0.59; H -0.76 0 0.59',
                  basis=basis, verbose=0)
        dm = scf.RHF(m).get_init_guess()
        p = SurfaceCPCM(m, surface_rule='compact', hydrogen_ng=110,
                        fp32_cache=False)
        p.lebedev_order = 23
        p.build()
        s = p.surface
        np.testing.assert_array_equal(s['ng_by_atom'], [194, 110, 110])
        assert (p._ao._sp is None) == (basis == '6-31g*')
        # Independent per-sphere construction, including the volume shift.
        rad = p.vdw_scale * pcm.modified_Bondi[m.atom_charges()]
        width = np.sqrt(16*np.pi*np.log(2)/s['ng_by_atom'])*rad / np.array(
            [pcm.XI[n] for n in s['ng_by_atom']])
        inner = np.sqrt(rad**2-width**2/28) - width/2
        xyz = s['grid_coords']
        for j, (start, stop) in enumerate(s['gslice_by_atom']):
            grid = MakeAngularGrid(int(s['ng_by_atom'][j]))
            points = m.atom_coords()[j] + rad[j]*grid[:, :3]
            t = (cdist(points, m.atom_coords())-inner)/width
            t[:, j] = 1.
            exposure = pcm.switch_h(t).prod(axis=1)
            keep = exposure*grid[:, 3]*4*np.pi > 1.e-16
            np.testing.assert_allclose(xyz[start:stop], points[keep], atol=1.e-14)
            np.testing.assert_allclose(s['switch_fun'][start:stop], exposure[keep],
                                       atol=2.e-14, rtol=0.)
        # Compare both directions against point 1/r AO integrals and
        # an independently assembled *Gaussian* surface operator.
        ao = m.intor('int1e_grids', grids=xyz)
        v = (1./cdist(xyz, m.atom_coords())) @ m.atom_charges() - np.einsum('pij,ij->p', ao, dm)
        z = s['charge_exp']
        r = cdist(xyz, xyz)
        np.fill_diagonal(r, 1.)
        a = erf(r / np.hypot(1/z[:, None], 1/z)) / r
        np.fill_diagonal(a, np.sqrt(2/np.pi)*z/s['switch_fun'])
        q = np.linalg.solve(a, -(1-1/p.eps)*v)
        e, field = p.kernel(dm)
        np.testing.assert_allclose(e, .5*q@v, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(field, -np.einsum('p,pij->ij', q, ao),
                                   atol=2.e-12, rtol=0.)
        for budget in (0, .04, 64):
            test = SurfaceCPCM(m, surface_rule='compact', hydrogen_ng=110,
                               factor_mib=0, ao_cache_mib=budget).build(ng=194)
            ec, vc = test.kernel(dm)
            np.testing.assert_allclose(ec, e, atol=3.e-9, rtol=0.)
            np.testing.assert_allclose(vc, field, atol=2.e-8, rtol=0.)
        p.reset()
        assert p._plan is None and p._ao is None
        np.testing.assert_array_equal(p.build(ng=110).surface['ng_by_atom'], [110]*3)
        with np.testing.assert_raises(ValueError):
            SurfaceCPCM(m, hydrogen_ng=110).build()
        with np.testing.assert_raises(ValueError):
            SurfaceCPCM(m, surface_rule='compact', hydrogen_ng=111).build()


def run():
    check_cpcm_fast_path()
    check_compact_cpcm()
    mol=gto.M(atom='O 0 0 0; H 0.75716 0 0.58626; H -0.75716 0 0.58626',
              basis='6-31g*', verbose=0)
    ref=pcm.PCM(mol)
    ref.build(ng=50)
    streamed=SurfaceCPCM(mol,ao_cache_mib=0)
    cached=SurfaceCPCM(mol,ao_cache_mib=2,fp32_cache=False)
    for sol in (streamed,cached): sol.build(ng=50)
    assert cached._ao._sp is None  # d polarization: retain the generic integral engine
    partial = SurfaceCPCM(mol, ao_cache_mib=.08, fp32_cache=False)
    partial.build(ng=50)
    assert 0 < partial._ao.cached_points < len(partial.surface["grid_coords"])
    partial._ao._block = 7
    assert streamed._ao.integrals is None
    assert cached._ao.integrals is not None
    rng=np.random.default_rng(21)
    # Intentionally nonsymmetric: an erroneous off-diagonal factor is visible.
    dm=rng.normal(size=(2,mol.nao,mol.nao)); q=rng.normal(size=(2,len(ref.surface['grid_coords'])))
    e=ref._get_v(dm); v=ref._get_vmat(q)
    np.testing.assert_allclose(cached._get_v(dm),e,rtol=3e-13,atol=1e-12)
    np.testing.assert_allclose(cached._get_vmat(q),v,rtol=3e-13,atol=1e-12)
    np.testing.assert_allclose(np.einsum('aij,aij->a',dm,v),-np.einsum('ap,ap->a',q,e),atol=2e-11)
    d=scf.RHF(mol).get_init_guess()
    check_compact(mol, d, dm)
    check_ief(mol, d, dm)
    check_dielectric_family(mol, d, dm)
    check_refinement(mol)
    check_atomic(mol, d, dm)
    check_offsets(mol, d, dm)
    check_cds_plan(mol)
    check_donor()
    check_quadrupole()
    check_spatial(mol, d, dm[0]+dm[0].T)
    check_screening(mol)
    check_layer(mol, d, dm[0]+dm[0].T)
    check_exterior()
    check_volume(mol, d, dm)
    e0,v0=ref._get_vind(d)
    for sol in (streamed,partial,cached):
        e1,v1=sol._get_vind(d)
        np.testing.assert_allclose(e1,e0,atol=1e-11,rtol=0)
        np.testing.assert_allclose(v1,v0,atol=1e-10,rtol=0)
        np.testing.assert_allclose(sol._B_dot_x(dm),ref._B_dot_x(dm),atol=1e-9,rtol=0)
    # A scanner must not reuse either geometry-specific cache after reset.
    old=cached.surface['grid_coords'].copy()
    new=mol.copy().set_geom_('O 0.2 0 0; H 0.95716 0 0.58626; H -0.55716 0 0.58626',inplace=False)
    cached.reset(new)
    assert cached._ao is None and cached._plan is None
    cached.build(ng=50)
    assert not np.allclose(cached.surface['grid_coords'],old)
    print('Exact packed AO adjoint, streamed fallback, direct boundary, response and geometry reset passed.')

if __name__=='__main__': run()
