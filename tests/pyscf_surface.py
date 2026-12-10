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
from solventkernals.pyscf_surface import SurfaceCPCM


def run():
    mol=gto.M(atom='O 0 0 0; H 0.75716 0 0.58626; H -0.75716 0 0.58626',
              basis='6-31g*', verbose=0)
    ref=pcm.PCM(mol)
    ref.build(ng=50)
    streamed=SurfaceCPCM(mol,ao_cache_mib=0)
    cached=SurfaceCPCM(mol,ao_cache_mib=2)
    for sol in (streamed,cached): sol.build(ng=50)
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
    e0,v0=ref._get_vind(d)
    for sol in (streamed,cached):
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
