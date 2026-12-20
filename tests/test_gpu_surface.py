"""Optional integration regression: real CUDA, same rule as the CPU adapter."""
from importlib.util import find_spec

if any(find_spec(m) is None for m in ('pyscf', 'cupy', 'gpu4pyscf')):
    raise SystemExit(77)

import cupy as cp
import numpy as np
from pyscf import gto, scf
from solventkernals.gpu_surface import CompactCPCM


def check():
    m = gto.M(atom='O 0 0 0; H 0.76 0 0.59; H -0.76 0 0.59', basis='6-31g', verbose=0)
    dm = scf.RHF(m).get_init_guess()
    batch = np.stack([dm, dm * .3])
    for budget in (64, 0):
        env = CompactCPCM(m, hydrogen_ng=110, ao_cache_mib=budget)
        env.lebedev_order = 23
        env.eps = 78.39
        cpu = env.to_cpu()
        expected, fock = cpu.kernel(dm)
        energy, field = env.kernel(cp.asarray(dm))
        assert isinstance(field, cp.ndarray) and isinstance(env._factor, cp.ndarray)
        assert (env._ao is None) == (budget == 0)
        assert env.relative_residual < 1.e-11
        np.testing.assert_allclose(float(energy), expected, atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(field.get(), fock, atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(env._B_dot_x(cp.asarray(batch)).get(),
                                   cpu._B_dot_x(batch), atol=1.e-9, rtol=0.)
        env.eps = 1.
        assert env._factor is None and env._ao is None
        e, v = env.kernel(cp.asarray(dm))
        assert float(e) == 0. and not cp.any(v)
        env.reset()
        assert env._intermediates is None and env._ao is None
    print('GPU compact surface, AO contraction, adjoint and response passed.')


if __name__ == '__main__':
    check()
