"""Analytic spatial PCM matrix derivatives, including degenerate modes."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

from importlib.util import find_spec
if find_spec('pyscf') is None or find_spec('numpy') is None:
    print('Spatial PCM derivatives need the optional PySCF and NumPy packages.')
    raise SystemExit(77)

import numpy as np
from numpy.testing import assert_allclose
from pyscf.data import radii
from solventkernals import solvent_parameters
from solventkernals._reflection_derivatives import Reflection, _scalar_jet
from solventkernals.pyscf_surface import _spatial_reflection


def energy_function(card, B):
    """Evaluate f(B) using only the original energy implementation."""
    lam, u = np.linalg.eigh(B)
    values = _spatial_reflection(card, (2*np.pi/radii.BOHR)/lam)
    return (u*values) @ u.T


def directions(n):
    rng = np.random.default_rng(471)
    for _ in range(3):
        x = rng.standard_normal((n, n))
        yield (x+x.T)/np.sqrt(8*n)


def test_multiple_root():
    # At B = λ I, noncommuting directions require both orders of the product.
    n = 7
    X, Y, _ = directions(n)
    lam = 3.5
    for name in ('water', '1,4-dioxane'):
        card = solvent_parameters(name)
        _, slope, curvature = _scalar_jet(card, np.array([lam]))
        m = Reflection(card, lam*np.eye(n))
        assert_allclose(m.first(X), slope[0]*X, atol=1.e-15, rtol=0)
        H = .5*curvature[0]*(X @ Y + Y @ X)
        assert_allclose(m.second(X, Y), H, atol=1.e-15, rtol=0)
        near = lam*np.eye(n) + 1.e-11*Y
        assert_allclose(Reflection(card, near).second(X, Y), H, atol=2.e-11, rtol=0)
        with np.testing.assert_raises(ValueError):
            Reflection(card, np.diag([0., lam]))


def test_mixed_modes():
    # Exact and near degeneracies, isolated roots and both the small- and
    # ordinary-argument branches of the dipole form factor.
    lam = np.array([1.4, 1.4, 1.4000000001, 1.400002, 2., 2., 6., 12., 43.])
    n = len(lam)
    u = np.linalg.qr(np.random.default_rng(296).standard_normal((n, n)))[0]
    B = (u*lam) @ u.T
    X, Y, Z = directions(n)
    for name in ('water', '1,4-dioxane', 'dmso'):
        card = solvent_parameters(name)
        m = Reflection(card, B)
        assert_allclose(m.value, energy_function(card, B), atol=3.e-15, rtol=0)
        d = m.first(X)
        H = m.second(X, Y)
        assert_allclose(H, m.second(Y, X), atol=3.e-13, rtol=0)
        assert_allclose(np.sum(Z*H), np.sum(X*m.second(Z, Y)), atol=3.e-12, rtol=0)

        h = 2.e-6
        d_fd = (energy_function(card, B+h*X)-energy_function(card, B-h*X))/(2*h)
        assert_allclose(d, d_fd, atol=2.e-9, rtol=0)
        dh = (Reflection(card, B+h*Y).first(X)-Reflection(card, B-h*Y).first(X))/(2*h)
        assert_allclose(H, dh, atol=4.e-9, rtol=0)

        # Independent mixed difference of four *values*, with no analytic
        # derivatives in the reference. The larger step reduces cancellation.
        h = 2.e-4
        mixed = sum(a*b*energy_function(card, B+h*(a*X+b*Y))
                    for a in (-1, 1) for b in (-1, 1))/(4*h*h)
        assert_allclose(H, mixed, atol=1.e-7, rtol=0)


if __name__ == '__main__':
    test_multiple_root()
    test_mixed_modes()
