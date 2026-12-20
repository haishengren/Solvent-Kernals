"""Periodic fixed-grid KH, PC+, and packing-cycle response checks."""
import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
if find_spec('scipy') is None:
    raise SystemExit(77)

import numpy as np
from numpy.testing import assert_allclose
import scipy
import solventkernals as sk
from libsolvent import _native
from cpu_api import two_site_bulk
from solventkernals.oz_derivatives import oz_derivatives

if (not hasattr(_native, '_oz_response_fields') or
        np.lib.NumpyVersion(scipy.__version__) < '1.12.0'):
    raise SystemExit(77)


def check():
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'pair.xvv'
        two_site_bulk(path, 0., 0., 1.)
        # A reciprocal, k-dependent off-diagonal coupling checks FFT indexing.
        meta = path.read_text().split('%FLAG XVV')[0]
        values = (1., .95, .2, .12, .2, .12, 1., .98)
        lines = [''.join(f'{v:24.16E}' for v in values[i:i+5]) for i in (0,5)]
        path.write_text(meta+'%FLAG XVV\n%FORMAT(1P5E24.16)\n'+'\n'.join(lines)+'\n')
        bulk = sk.load_amber_xvv(str(path))
    params = sk.SolventParameters()
    sk.apply_amber_xvv(params, bulk)
    xyz = np.array([[-.591, -.103, .243], [.675, .178, -.134]])
    mask = [1]

    def request(r, charged=True):
        atoms = []
        for pos, charge in zip(r, (-.013, .013)):
            a = sk.Atom(6,charge if charged else 0.,1.5,sk.Vec3(*pos))
            a.rism_lj_sigma, a.rism_lj_epsilon = 1.55, .003
            atoms.append(a)
        q = sk.SolvationRequest(sk.Molecule(atoms),params,sk.ModelKind.RISM3D)
        q.parallel.backend = sk.ParallelBackend.Kokkos
        q.grid_points, q.grid_spacing, q.rism_minimum_distance = 12, .8, .5
        q.rism_grid_center = sk.Vec3(.021, -.034, .056)
        q.rism_mixing, q.max_iterations, q.convergence_threshold = 1., 400, 1.e-12
        q.rism_iteration.stationary_energy = True
        return q

    def energies(r, charged=True):
        # Only the independent scalar API is used for numerical references.
        c = sk.oz_packing_cycle(request(r, charged), mask, .25, False)
        w = c.charged
        return np.array([w.energy, sk.oz_pressure(bulk,w.energy,w.direct_moment).pcplus,
                         c.evaluate(bulk,-12.,1.), c.evaluate(bulk,-12.,400.)])

    ref = energies(xyz)
    models = [('kh',None), ('pc+',None), ('cycle',1.), ('cycle',400.)]
    ans = [oz_derivatives(request(xyz), bulk, model=m, wca_sites=mask, tagged_moment=-12.,
                          tagged_entropy_volume=v, response_tol=1.e-11) for m,v in models]
    assert_allclose([r.energy for r in ans], ref, atol=1.e-10, rtol=0.)
    h = 2.e-5
    basis = np.eye(xyz.size).reshape((-1,)+xyz.shape)
    for i,x in enumerate(basis):
        a,b = energies(xyz+h*x), energies(xyz-h*x)
        assert_allclose([r.gradient.ravel()[i] for r in ans], (a-b)/(2*h), atol=1.e-6)
        assert_allclose([r.hessian[i,i] for r in ans], (a-2*ref+b)/h**2, atol=6.e-4)
        for j,y in enumerate(basis[:i]):
            u,v,w,t = [energies(xyz+h*d) for d in (x+y,x-y,-x+y,-x-y)]
            assert_allclose([r.hessian[i,j] for r in ans], (u-v-w+t)/(4*h*h), atol=6.e-4)

    # No charging work for a neutral guest without partial charges.
    neutral = oz_derivatives(request(xyz,False), bulk, model='cycle', order=1,
                             tagged_moment=-12., tagged_entropy_volume=1., wca_sites=mask)
    assert neutral.hessian is None
    a,b = [energies(xyz+s*h*basis[0],False)[2] for s in (1,-1)]
    assert_allclose(neutral.gradient[0,0], (a-b)/(2*h), atol=1.e-6)
    direct = oz_derivatives(request(xyz), bulk, model='kh', order=1, shift=0., wca_sites=mask)
    assert_allclose(direct.gradient, ans[0].gradient, atol=1.e-9)
    with np.testing.assert_raises(ValueError):
        oz_derivatives(request(xyz), bulk, model='cycle')
    with np.testing.assert_raises(RuntimeError):
        oz_derivatives(request(xyz), bulk, model='pc+', maxiter=1)
    with np.testing.assert_raises_regex(ValueError, 'distance floor'):
        q = request(xyz)
        corner = np.asarray(q.rism_grid_center.as_tuple()) + q.grid_spacing*.5
        q.rism_minimum_distance = np.linalg.norm(corner-xyz[1])
        oz_derivatives(q,bulk,wca_sites=mask)
    with np.testing.assert_raises_regex(ValueError, 'same XVV'):
        q = request(xyz)
        q.solvent.temperature += 1
        oz_derivatives(q,bulk,wca_sites=mask)


if __name__ == '__main__':
    sk.initialize_parallel()
    try:
        check()
    finally:
        sk.finalize_parallel()
