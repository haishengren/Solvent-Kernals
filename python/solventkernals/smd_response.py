"""Analytic equilibrium nuclear response for the SWIG PreparedSMD adapter.

Derivatives of the scalar and mode-resolved boundary use the same Lagrangian.
All internal energies and coordinates are in atomic units. No displaced SCF
or differentiated eigenvectors are involved.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from pyscf import df, gto, lib, scf
from pyscf.solvent.grad import pcm as pcm_grad
from pyscf.solvent.hessian import pcm as pcm_hess


@dataclass(frozen=True)
class SMDResponse:
    """Solution energy (Eh), gradient (atom, xyz), Hessian (atom, atom, xyz, xyz)."""
    energy: float
    gradient: np.ndarray
    hessian: Optional[np.ndarray]


def _sym(x):
    return (x+x.T)*.5


def _sources(env, dm, q, second):
    """Partial derivatives at fixed AO density of v and the solvent Fock matrix.

    Translational invariance of a three-center integral makes the derivative
    on each AO center relative to the probe owner. Contract the two types of
    second AO derivatives with q immediately, rather than storing v''.
    """
    m, surf = env.mol, env.surface
    n, ng = m.natm, len(q)
    v1 = np.zeros((n, 3, ng))
    h2 = np.zeros((n, 3, n, 3))
    h1 = np.zeros((n, 3, m.nao, m.nao)) if second else None
    nuclei = gto.fakemol_for_charges(m.atom_coords())
    Z = m.atom_charges()
    aos = [slice(a, b) for a, b in m.aoslice_by_atom()[:, 2:]]
    for owner, (start, end) in enumerate(surf['gslice_by_atom']):
        # Bound the nine-component second-integral workspace.
        for left, right in lib.prange(start, end, max(1, 2**20 // m.nao**2)):
            s = slice(left, right)
            probes = gto.fakemol_for_charges(surf['grid_coords'][s],
                                             expnt=surf['charge_exp'][s]**2)
            probes.cart = m.cart

            def nuclear(name):
                return gto.mole.intor_cross(m._add_suffix(name), nuclei, probes)

            def electronic(name):
                return df.incore.aux_e2(m, probes, intor=m._add_suffix(name), aosym='s1')

            dx = electronic('int3c2e_ip1')
            dn = nuclear('int2c2e_ip1')
            if second:
                # A and B label the two basis functions, C the translating probe.
                aa = (electronic('int3c2e_ipip1') @ q[s]).reshape(3, 3, m.nao, m.nao)
                ab = (electronic('int3c2e_ipvip1') @ q[s]).reshape(3, 3, m.nao, m.nao)
                nn = -(nuclear('int2c2e_ip1ip2') @ q[s]).reshape(3, 3, n)
                contracted = dx @ q[s]
            for i, a in enumerate(aos):
                if i == owner:
                    continue
                vi = 2*np.einsum('dijg,ij->dg', dx[:, a], dm[a])-Z[i]*dn[:, i]
                v1[i, :, s] += vi
                v1[owner, :, s] -= vi
                if not second:
                    continue
                for k, sign in ((i, 1), (owner, -1)):
                    h1[k, :, a, :] += sign*contracted[:, a]
                    h1[k, :, :, a] += sign*contracted[:, a].transpose(0, 2, 1)
                for j, b in enumerate(aos):
                    if j == owner:
                        continue
                    hij = -2*np.einsum('xyij,ij->xy', ab[:, :, a, b], dm[a, b])
                    if i == j:
                        hij += Z[i]*nn[:, :, i] - 2*np.einsum('xyij,ij->xy', aa[:, :, a], dm[a])
                    h2[i, :, j] += hij
                    h2[owner, :, owner] += hij
                    h2[owner, :, j] -= hij
                    h2[i, :, owner] -= hij
    return v1.reshape(3*n, ng), h1, h2.reshape(3*n, 3*n)


class _Layers:
    """Weighted SWIG layers. The weighted single-layer diagonal is constant."""

    def __init__(self, env, second):
        op, s = env._intermediates, env.surface
        self.t = t = np.sqrt(op['A'])
        self.m = t[:, None]*op['S']*t
        self.n = t[:, None]*op['D']*t/(2*np.pi)
        self.s0 = op['S'].copy()
        np.fill_diagonal(self.s0, 0.)
        self.d0 = op['D']/(2*np.pi)
        nf = env.mol.natm
        # The last nucleus supplies the origin; all surface quantities depend
        # on relative positions only.
        self.k = k = 3*(nf-1)
        owner = np.zeros((nf-1, len(t)))
        for i, (a, b) in enumerate(s['gslice_by_atom'][:-1]):
            owner[i, a:b] = 1.
        self.owner = owner
        df1, da = pcm_grad.get_dF_dA(s)
        self.t1 = da.reshape(len(t), -1).T[:k]/(2*t)
        d, m, _ = pcm_grad.get_dD_dS(s, df1, with_D=True)
        self.s1, self.d1 = m.transpose(2, 0, 1), d.transpose(2, 0, 1)/(2*np.pi)
        if second:
            _, a2 = pcm_hess.get_d2F_d2A(s)
            a2 = a2.transpose(0, 2, 1, 3, 4).reshape(3*nf, 3*nf, len(t))
            self.t2 = (.5*a2[:k, :k]-self.t1[:, None]*self.t1[None])/t
            d2, self.s2 = pcm_hess.get_d2D_d2S(s, with_D=True)
            self.d2 = d2/(2*np.pi)

    def first(self, i):
        o = self.owner[i//3]
        dt = self.t1[i]
        w = np.outer(dt, self.t)
        w = w+w.T
        r = (o[:, None]-o)*self.t[:, None]*self.t
        return (w*self.s0+r*self.s1[i%3], w*self.d0+r*self.d1[i%3])

    def curvature(self, adj_m, adj_n):
        """Contract layer curvatures against their adjoints without a 4-D jet."""
        t, dt, k = self.t, self.t1, self.k
        # Weight changes, including derivatives of the switching functions.
        c = adj_m*self.s0+adj_n*self.d0
        c = c+c.T
        result = self.t2 @ (c @ t) + dt @ c @ dt.T
        for x in range(3):
            p = adj_m*self.s1[x] + adj_n*self.d1[x]
            # For the mixed weight/position term the probe-to-probe
            # displacement reverses sign under interchange of the nodes.
            p = p-p.T
            mix = ((self.owner*(p@t))-(self.owner*t)@p.T) @ dt.T
            result[x::3] += mix
            result[:, x::3] += mix.T
            for y in range(3):
                p = adj_m*self.s2[x, y]+adj_n*self.d2[x, y]
                p *= t[:, None]*t
                c = p+p.T
                block = -self.owner @ c @ self.owner.T
                block.flat[::k//3+1] += self.owner @ c.sum(axis=1)
                result[x::3, y::3] += block
        return result


def _fixed_density(env, dm, second):
    """Return explicit gradient, Hessian and Fock derivative at fixed density."""
    if env.fp32_cache or (env._ao is not None and env._ao._compact is not None):
        raise ValueError('Prepare and converge SMD with fp32_cache=False for nuclear derivatives')
    if env.frozen or env._bonds or env._length or env.exterior_mesh is not None:
        raise NotImplementedError('Nuclear derivatives require equilibrium SMD with the standard cavity')
    env._ensure()
    if env.surface_discretization_method.upper() != 'SWIG':
        raise NotImplementedError('Analytic SMD response requires SWIG')
    dm = np.asarray(dm)
    if dm.shape != (env.mol.nao, env.mol.nao) or not np.isrealobj(dm) or not np.allclose(dm, dm.T):
        raise ValueError('Expected a real symmetric, spin-summed AO density')
    layers = _Layers(env, second)
    M, N, t, k = layers.m, layers.n, layers.t, layers.k
    if env.spatial_response:
        from ._reflection_derivatives import Reflection
        spec = Reflection(env._card, M)
        F = spec.value
    else:
        spec = None
        F = np.eye(len(t))*env._intermediates['f_epsilon']

    # Weighted primal: M p = y,   y = F [N(w+y)-w].  Energy = w.p/2.
    # Adjoint: M u = w,   (I-N^T F) l = u.  b=F l.
    v = env.v_grids_n - env._get_v(dm[None])[0]
    w = t*v
    fm = lu_factor(M)
    fn = lu_factor(np.eye(len(t))-F@N)
    y = lu_solve(fn, F@(N@w-w))
    p, u = lu_solve(fm, np.column_stack((y, w))).T
    l = lu_solve(fn, u, trans=1)
    z, b = w+y, F@l
    d = N@z-w
    a = p+N.T@b-b
    ld = _sym(np.outer(l, d))
    am = -np.outer(u, p)
    if spec is not None:
        am += spec.first(ld)
    an = np.outer(b, z)

    v1, h1, h2 = _sources(env, dm, .5*t*a, second)
    dt = layers.t1
    w1 = t*v1[:k]+dt*v
    g = w1@a
    if second:
        h = layers.curvature(am, an)
        h += layers.t2 @ (v*a)
        mix = (dt*a) @ v1[:k].T
        h += mix+mix.T
        a1 = np.empty_like(w1)
        # Store first-order layer displacements only, never their full
        # second derivatives. The trace identity for D²F exchanges ld and M_i.
        m1 = np.empty((k, len(t), len(t)))
        n1 = np.empty_like(m1)
        for i in range(k):
            m1[i], n1[i] = layers.first(i)
    for j in range(k):
        mj, nj = (m1[j], n1[j]) if second else layers.first(j)
        g[j] += np.sum(am*mj)+b@nj@z
        if not second:
            continue
        fj = spec.first(mj) if spec is not None else None
        rhs = F@(nj@z+N@w1[j]-w1[j])
        if fj is not None:
            rhs += fj@d
        yj = lu_solve(fn, rhs)
        pj, uj = lu_solve(fm, np.column_stack((yj-mj@p, w1[j]-mj@u))).T
        rhs = uj+nj.T@b
        if fj is not None:
            rhs += N.T@(fj@l)
        lj = lu_solve(fn, rhs, trans=1)
        bj = F@lj
        if fj is not None:
            bj += fj@l
        zj = w1[j]+yj
        dj = nj@z+N@zj-w1[j]
        a1[j] = pj+nj.T@b+N.T@bj-bj
        dam = -np.outer(uj, p)-np.outer(u, pj)
        if spec is not None:
            dam += spec.first(_sym(np.outer(lj, d)+np.outer(l, dj)))+spec.second(mj, ld)
        dan = np.outer(bj, z)+np.outer(b, zj)
        h[:, j] += w1@a1[j]+np.einsum('iab,ab->i', m1, dam)+np.einsum('iab,ab->i', n1, dan)

    n = env.mol.natm
    # Back-transform derivatives of the relative coordinates.
    transform = np.kron(np.column_stack((np.eye(n-1), -np.ones(n-1))), np.eye(3))
    grad = (.5*transform.T@g).reshape(n, 3)
    if not second:
        return grad, None, None
    dq = .5*transform.T@(dt*a+t*a1)
    h1 += env._get_vmat(dq).reshape(h1.shape)
    h2 += .5*transform.T@h@transform
    return grad, _sym(h2).reshape(n, 3, n, 3).transpose(0, 2, 1, 3), h1


class _EquilibriumHessian:
    """Supply explicit solvent Fock derivatives to the host's CPHF/CPKS."""

    def make_h1(self, mo_coeff, mo_occ, chkfile=None, atmlst=None, verbose=None):
        h1 = super().make_h1(mo_coeff, mo_occ, chkfile=chkfile, atmlst=atmlst, verbose=verbose)
        for i, block in enumerate(self._reaction_h1):
            h1[i] += block
        return h1


def _check(mf):
    from .pyscf_surface import PreparedSMD
    if not isinstance(getattr(mf, 'with_solvent', None), PreparedSMD):
        raise TypeError('Converge mf.SMD(PreparedSMD(...)) first')
    if (not isinstance(mf, scf.hf.RHF) or mf.mol.spin or mf.mol.has_ecp()
            or isinstance(mf, scf.rohf.ROHF) or not np.isrealobj(mf.mo_coeff)):
        raise NotImplementedError('Expected a closed-shell all-electron RHF/RKS calculation')
    if 'e_cds' not in mf.scf_summary:
        raise ValueError('Use mf.SMD(env) so that the energy contains CDS')
    if not mf.converged or mf.mol is not mf.with_solvent.mol:
        raise ValueError('Expected converged SCF and identical solvent and SCF geometries')


def nuclear_derivatives(mf, *, order=2):
    """Relaxed *solution* derivatives for a converged, restricted SMD SCF.

    Subtract a separate gas-phase gradient/Hessian for the solvation change.
    Use fp32_cache=False in PreparedSMD, and order=1 for the gradient only.
    No differentiation of rounded integral maps, donor offsets or the optional
    sphere model is defined. The Hessian follows PySCF's (A,B,x,y) order.
    For RKS we differentiate at fixed XC quadrature nodes and weights, as
    in the host RKS Hessian. Check convergence with XC grid density before
    interpreting curvatures. The SWIG nodes and weights are differentiated.
    """
    _check(mf)
    if order not in (1, 2):
        raise ValueError('order must be 1 or 2')
    env = mf.with_solvent
    dm = mf.make_rdm1()
    grad, hess, dv = _fixed_density(env, dm, order == 2)
    from .native_derivatives import smd_cds_derivatives
    _, cds1, cds2 = smd_cds_derivatives(mf.mol, env._card)
    host = mf.undo_solvent()
    gr = host.nuc_grad_method()
    gr.base = mf
    if hasattr(gr, "grid_response"):
        gr.grid_response = False  # same fixed XC quadrature as the RKS Hessian
    grad += gr.kernel()+cds1
    if order == 2:
        h = host.Hessian()
        h.base = mf
        if hasattr(h, "grid_response"):
            h.grid_response = False
        h = lib.set_class(h, (_EquilibriumHessian, h.__class__))
        h._reaction_h1 = dv
        with lib.temporary_env(env, equilibrium_solvation=True):
            hess += h.kernel()+cds2
    return SMDResponse(float(mf.e_tot), grad, hess)
