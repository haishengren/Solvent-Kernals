"""Relaxed SWIG-SMD nuclear response. Displacements are validation only."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
from importlib.util import find_spec
if any(find_spec(k) is None for k in ('pyscf','scipy','numpy')):
    raise SystemExit(77)

import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import dft, gto, scf
from pyscf.solvent import pcm, smd
from solventkernals.pyscf_surface import PreparedSMD
from solventkernals.native_derivatives import smd_cds_derivatives

mol = gto.M(atom='O 0.1 -.09 .087; H .75716 0 .58626; H -.75716 0 .58626',
            basis='sto-3g',verbose=0)
xyz = mol.atom_coords()


def solve(x, spatial, compact=False):
    m = mol.set_geom_(x, unit='Bohr', inplace=False)
    p = PreparedSMD(m, '1,4-dioxane', spatial_response=spatial, fp32_cache=compact)
    p.lebedev_order = 11
    mf = scf.RHF(m).SMD(p).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    assert mf.converged
    return mf


def check():
    # Independent scalar electrostatics and orbital relaxation from PySCF.
    ref = pcm.PCM(mol)
    ref.method = 'IEF-PCM'
    ref.lebedev_order = 11
    mf = solve(xyz, False)
    p = mf.with_solvent
    ref.eps = p.eps
    ref.radii_table = smd.smd_radii(p._card.smd_hbond_acidity)
    other = scf.RHF(mol).PCM(ref).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    cds, g, h = smd_cds_derivatives(mol, p._card)
    r = p.nuclear_derivatives(mf)
    assert_allclose(r.energy, other.e_tot+cds, atol=1.e-10, rtol=0)
    assert_allclose(r.gradient, other.nuc_grad_method().kernel()+g, atol=1.e-8, rtol=0)
    assert_allclose(r.hessian, other.Hessian().kernel()+h, atol=3.e-7, rtol=0)

    mf = solve(xyz, True)
    p = mf.with_solvent
    r = p.nuclear_derivatives(mf)
    assert_allclose(r.gradient, mf.nuc_grad_method().kernel(), atol=1.e-10)
    assert_allclose(r.hessian, r.hessian.transpose(1,0,3,2), atol=1.e-10)
    assert_allclose(r.hessian.sum(axis=0), 0, atol=5.e-8)
    step = 3.e-5
    # Dense directions exercise all diagonal and mixed Cartesian blocks.
    for d in np.random.default_rng(10).normal(size=(2,*xyz.shape)):
        plus, minus = (solve(xyz+sign*step*d, True) for sign in (1,-1))
        assert_allclose((plus.e_tot-minus.e_tot)/(2*step), np.sum(r.gradient*d), atol=5.e-8)
        dg = (plus.nuc_grad_method().kernel()-minus.nuc_grad_method().kernel())/(2*step)
        assert_allclose(dg, np.einsum('ijab,jb->ia', r.hessian, d), atol=2.e-6)
    assert r.energy == mf.e_tot
    assert p.nuclear_derivatives(mf, order=1).hessian is None
    with assert_raises(ValueError):
        p.nuclear_derivatives(mf, order=3)
    bad = solve(xyz, True, True)
    with assert_raises(ValueError):
        bad.with_solvent.nuclear_derivatives(bad)
    with assert_raises(ValueError):
        p.nuclear_derivatives(bad)


def check_rks():
    # Compare like-for-like at the host's fixed XC quadrature. The solvent
    # surface itself is always moving with the molecule.
    m = gto.M(atom="H 0 0 0; F 0 0 .917", basis="6-31g*", verbose=0)
    gas = dft.RKS(m, xc="PBE0").density_fit(auxbasis="def2-universal-jkfit")
    gas.grids.level = 1
    gas.small_rho_cutoff = 0
    gas.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    p = PreparedSMD(m, "water", spatial_response=False, fp32_cache=False)
    ref = pcm.PCM(m)
    ref.method = 'IEF-PCM'
    ref.lebedev_order = p.lebedev_order = 17
    ref.eps = p.eps
    ref.radii_table = smd.smd_radii(p._card.smd_hbond_acidity)
    m1 = gas.copy().PCM(ref).run(dm0=gas.make_rdm1())
    m2 = gas.copy().SMD(p).run(dm0=gas.make_rdm1())
    r = p.nuclear_derivatives(m2)
    _, g, h = smd_cds_derivatives(m, p._card)
    assert_allclose(r.gradient, m1.nuc_grad_method().kernel()+g, atol=1.e-8, rtol=0)
    assert_allclose(r.hessian, m1.Hessian().kernel()+h, atol=3.e-7, rtol=0)


if __name__ == '__main__':
    check()
    check_rks()
