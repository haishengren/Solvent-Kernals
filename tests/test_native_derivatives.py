"""Direct energy checks of all Cartesian response components, without PySCF SCF."""
from importlib.util import find_spec
import os

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

if find_spec('numpy') is None or find_spec('scipy') is None:
    print('Analytic hard-sphere derivatives require NumPy and SciPy.')
    raise SystemExit(77)

import numpy as np
from numpy.testing import assert_allclose
import solventkernals as sk
from solventkernals.native_derivatives import native_derivatives, smd_cds_derivatives


_WATER = np.array([[.13, -.11, .07], [.8872, .476, .10], [-.6272, .476, -.03]])


def _request(model):
    q = sk.make_request(_WATER.tolist(), [-.834, .417, .417], atomic_numbers=[8, 1, 1],
                        radii=[1.52, 1.2, 1.2], model=model, solvent='water')
    q.continuum_solver = sk.ContinuumSolver.DenseCollocation
    q.continuum_cavity = sk.ContinuumCavity.HardSphere
    q.surface_points_per_atom = 32
    return q


def _energy_differences(energy, x, step):
    """Central gradient and Hessian from scalar energies only."""
    zero = energy(x)
    dx = np.eye(x.size).reshape((-1,) + x.shape)*step
    g = np.empty(x.size)
    h = np.empty((x.size, x.size))
    for i, di in enumerate(dx):
        ep, em = energy(x+di), energy(x-di)
        g[i] = (ep-em)/(2*step)
        h[i, i] = (ep - 2*zero + em)/step**2
        for j, dj in enumerate(dx[:i]):
            h[i, j] = h[j, i] = (energy(x+di+dj) - energy(x+di-dj) -
                                   energy(x-di+dj) + energy(x-di-dj))/(4*step**2)
    return g.reshape(x.shape), h


def test_all_components():
    for model in ('iefpcm', 'cosmo', 'smd'):
        q = _request(model)
        atoms = q.molecule.atoms

        def energy(x):
            for atom, r in zip(atoms, x):
                atom.position = sk.Vec3(*r)
            q.molecule = sk.Molecule(atoms)
            return sk.evaluate_cpu(q).energy

        e, g, h = native_derivatives(q)
        assert q.derivatives == sk.DerivativeLevel.Energy
        assert_allclose(e, energy(_WATER), atol=1.e-12, rtol=0)
        assert_allclose(h, h.T, atol=1.e-13, rtol=0)
        assert_allclose(g.sum(axis=0), 0., atol=1.e-12)
        assert_allclose(h.reshape(3, 3, 9).sum(axis=0), 0., atol=1.e-11)
        step = 3.125e-5 if model == 'smd' else 1.e-3
        g1, h1 = _energy_differences(energy, _WATER, step)
        g2, h2 = _energy_differences(energy, _WATER, 2*step)
        assert_allclose(g, (4*g1-g2)/3., atol=1.e-9, rtol=0)
        atol = 5.e-6 if model == 'smd' else 5.e-9
        assert_allclose(h, (4*h1-h2)/3., atol=atol, rtol=0)


def test_pyscf_cds():
    if find_spec('pyscf') is None:
        return
    from libsolvent import EV_PER_HARTREE
    from pyscf import gto
    from solventkernals.pyscf_surface import smd_cds_plan

    # Exercise C-N branching, N-C triple, O-C short contact, moving SAS
    # endpoints and molecular tensions under both aqueous and organic cards.
    mol = gto.M(atom='C 0 0 0; N 1.19 0 0; C -1.45 .1 .03; O -2.07 1.18 -.1; '
                     'H -1.85 -.72 .31', unit='Angstrom', verbose=0)
    for name in ('water', 'acetonitrile'):
        card = sk.solvent_parameters(name)

        def energy(x):
            m = mol.set_geom_(x, unit='Bohr', inplace=False)
            plan = smd_cds_plan(m, probe_radius=card.smd_probe_radius)
            return plan.evaluate(card).energy / EV_PER_HARTREE

        x = mol.atom_coords()
        e, g, h = smd_cds_derivatives(mol, name)
        assert_allclose(e, energy(x), atol=1.e-14, rtol=0)
        g0, h0 = _energy_differences(energy, x, 1.e-4)
        assert_allclose(g, g0, atol=1.e-9, rtol=0)
        assert_allclose(h.transpose(0, 2, 1, 3).reshape(x.size, x.size), h0,
                        atol=2.e-8, rtol=0)


def test_domain():
    q = _request('smd')
    q.smd_radii_mode = sk.SmdRadiiMode.AtomProvided
    with np.testing.assert_raises(ValueError):
        native_derivatives(q)
    q = _request('iefpcm')
    q.continuum_cavity = sk.ContinuumCavity.SWIG
    with np.testing.assert_raises(ValueError):
        native_derivatives(q)
    q = _request('cosmo')
    q.solvent.dielectric = 1.
    e, g, h = native_derivatives(q)
    assert e == 0. and not np.any(g) and not np.any(h)


if __name__ == '__main__':
    test_all_components()
    test_pyscf_cds()
    test_domain()
