"""Cartesian derivatives of periodic fixed-charge 3D-RISM (NumPy, SciPy >= 1.12).

The Kokkos solver supplies the converged closure densities, thermodynamic
quantities and the Fourier blocks of the shifted inverse susceptibility.
Host linear algebra differentiates the converged equations, not the DIIS steps.
"""
from dataclasses import dataclass
from math import atan, exp, expm1, sqrt
from typing import Optional

import numpy as np
from scipy.fft import irfftn, rfftn
from scipy.sparse.linalg import LinearOperator, gmres

import libsolvent as sk
from libsolvent import _native

_KB = 8.617333262145e-5
_KE = 14.3996454784255
_FFT_AXES = (-3, -2, -1)


@dataclass(frozen=True)
class OzDerivatives:
    """Solvation energy (eV), gradient (N,3; eV/Å), Hessian (3N,3N; eV/Å²).

    The last two fields are the maximum closure defect and maximum relative
    residual of the preconditioned linear solves (zero if no solve was needed).
    """
    energy: float
    gradient: np.ndarray
    hessian: Optional[np.ndarray]
    closure_residual: float
    response_residual: float


def _edge(a2, z):
    # J_p = integral from 0 to z of (a^2 + t^2)^(-p) dt.
    a = sqrt(a2)
    j = np.zeros(7)
    j[1] = atan(z / a) / a
    for p in range(2, 7):
        j[p] = (z / (a2 + z*z)**(p-1) + (2*p-3)*j[p-1]) / (2*(p-1)*a2)
    return j


def _tail(u, half, c6, c12):
    """Derivatives of the LJ integral outside the box, relative to one atom.

    Translation differentiates a volume into oriented faces; a second
    tangential derivative gives oriented edges. A second normal derivative
    raises the power in the face integral by one.
    """
    distances = half + np.outer(u, [1., -1.])
    grad = np.zeros(3)
    hess = np.zeros((3, 3))
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for sign_i, d in zip((-1, 1), distances[i]):
            boundary = np.zeros(7)
            for sign_j, y in zip((-1, 1), distances[j]):
                for z in distances[k]:
                    edge = _edge(d*d + y*y, z)
                    boundary += y*edge + z*_edge(d*d + z*z, y)
                    hess[i, j] -= sign_i*sign_j*(c6*edge[3] + c12*edge[6])
            face = 0.
            for p in range(2, 8):
                face = (boundary[p-1] + 2*(p-2)*face)/(2*(p-1)*d*d)
                if p in (3, 6):
                    grad[i] += sign_i*(c6 if p == 3 else c12)*face
                if p in (4, 7):
                    hess[i, i] += 2*(p-1)*d*(c6 if p == 4 else c12)*face
        hess[j, i] = hess[i, j]
    return grad, hess


def _periodic(samples):
    """Apply the linear zero-mean periodic Coulomb map to padded derivatives."""
    n = samples.shape[-1] - 6
    interior = samples[..., 3:-3, 3:-3, 3:-3]
    rhs = np.zeros_like(interior)
    for axis in _FFT_AXES:
        # Put each face normal last. Only the three boundary layers differ
        # between the open and periodic Laplacian stencils.
        face = np.moveaxis(samples, axis, -1)[..., 3:-3, 3:-3, :]
        jump = np.moveaxis(rhs, axis, -1)
        for d, coeff in enumerate((1.5, -.15, 1/90), 1):
            jump[..., :d] += coeff*(face[..., 3-d:3] - face[..., n+3-d:n+3])
            jump[..., -d:] += coeff*(face[..., n+3:n+3+d] - face[..., 3:3+d])
    s = np.sin(np.pi*np.arange(n)/n)**2
    v = -4*s*(1+s*(1/3+s*8/45))
    lap = v[:, None, None] + v[None, :, None] + v[None, None, :n//2+1]
    lap[0, 0, 0] = np.inf
    correction = irfftn(rfftn(rhs, axes=_FFT_AXES)/lap, s=(n,)*3, axes=_FFT_AXES)
    return interior - np.mean(interior, axis=_FFT_AXES, keepdims=True) + correction


def _radial(delta, f, curvature):
    """Cartesian derivatives w.r.t. the atom; delta points to the sample."""
    first = delta * f
    if curvature is None:
        return first
    i, j = np.triu_indices(3)
    second = delta[i]*delta[j]*curvature
    second[i == j] -= f
    return np.concatenate((first, second))


def _potentials(q, sites, wca, charged, weight, second):
    """Generate du/dx and contract d²u/dx² immediately, one atom at a time."""
    n, dx = q.grid_points, q.grid_spacing
    floor = q.rism_minimum_distance
    atoms = q.molecule.atoms
    dim = 3*len(atoms)
    first = np.empty((dim, len(sites), n**3))
    direct = np.zeros((dim, dim)) if second else None
    tail_g, tail_H = np.zeros(dim), np.zeros((dim, dim)) if second else None
    center = np.asarray(q.rism_grid_center.as_tuple())
    core = np.s_[3:-3, 3:-3, 3:-3]
    axis = (np.arange(-3, n+3) - (n-1)*.5)*dx
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij')[::-1])
    for a, atom in enumerate(atoms):
        pos = np.asarray(atom.position.as_tuple()) - center
        delta = grid - pos[:, None, None, None]
        r = np.sqrt(np.sum(delta*delta, axis=0))
        ion = charged and atom.charge and any(s.charge for s in sites)
        lj = atom.rism_lj_epsilon and any(s.lj_epsilon for s in sites)
        if (ion or lj) and np.any(np.isclose(r[core], floor, rtol=1e-14, atol=0)):
            raise ValueError("OZ derivative undefined at the distance floor")
        coulomb = None
        if ion:
            safe = np.maximum(r, floor)
            f = np.where(r > floor, _KE*atom.charge/safe**3, 0.)
            coulomb = _periodic(_radial(delta, f, 3*f/safe**2 if second else None))
        r = r[core]
        delta = delta[(slice(None),)+core]
        inv2 = np.where(r > floor, np.maximum(r, floor)**-2, 0.)
        block = slice(3*a, 3*a+3)
        c6 = c12 = 0.
        for s, site in enumerate(sites):
            eps = sqrt(atom.rism_lj_epsilon*site.lj_epsilon)
            sigma = .5*(atom.rism_lj_sigma + site.lj_sigma)
            z = (sigma*sigma*inv2)**3
            if s in wca:
                if second and eps and np.any(np.isclose(z, .5, rtol=1e-14, atol=0)):
                    raise ValueError("OZ Hessian undefined at a WCA pair minimum")
                z = np.where(z > .5, z, 0.)
            else:
                c6 -= 4*site.bulk_density*eps*sigma**6
                c12 += 4*site.bulk_density*eps*sigma**12
            f = 24*eps*z*(2*z-1)*inv2
            curvature = 24*eps*z*(28*z-8)*inv2**2 if second else None
            du = _radial(delta, f, curvature)
            if coulomb is not None:
                du += site.charge*coulomb
            first[block, s] = du[:3].reshape(3, -1)
            if second:
                i, j = np.triu_indices(3)
                h = direct[block, block]
                h[i, j] += du[3:].reshape(6, -1) @ weight[s]
                h[j, i] = h[i, j]
        if c6 or c12:
            tail_g[block], h = _tail(pos, .5*n*dx, c6, c12)
            if second:
                tail_H[block, block] = h
    return first.reshape(dim, -1), direct, tail_g, tail_H


class _Response:
    """Left/right preconditioning of A = D + (I-D) chi, where D=H'(a)."""

    def __init__(self, inverse, shift, slope, tol, maxiter):
        self.inverse = inverse
        self.shape = (inverse.shape[2],)*3
        self.shift = shift
        self.tol = tol
        self.maxiter = maxiter
        self.residual = 0.
        self.scale = shift/(slope+shift*(1-slope))
        self.local = self.scale*(1-slope)
        self.nonlocal_ = self.scale*(slope-shift*(1-slope))

    def apply(self, x, transpose=False):
        # B=(chi+shift I)^-1, real even Fourier blocks, site-major flattening.
        spec = rfftn(x.reshape((-1,)+self.shape), axes=_FFT_AXES)
        product = np.einsum("ij...,j...->i...",
                            self.inverse.swapaxes(0, 1) if transpose else self.inverse, spec)
        return irfftn(product, s=self.shape, axes=_FFT_AXES).ravel()

    def solve(self, rhs, transpose=False):
        def action(x):
            if transpose:
                return self.local*x + self.apply(self.nonlocal_*x, True)
            return self.local*x + self.nonlocal_*self.apply(x)

        size = rhs.size
        matrix = LinearOperator((size, size), matvec=action, dtype=float)
        x, info = gmres(matrix, rhs, rtol=self.tol, atol=0., maxiter=self.maxiter,
                        restart=30, callback_type='legacy', callback=lambda _: None)
        if info:
            raise RuntimeError(f"OZ response GMRES failed to converge in {info} iterations")
        norm = np.linalg.norm(rhs)
        rel = np.linalg.norm(action(x)-rhs)/norm if norm else 0.
        if not np.isfinite(rel) or rel > 1.01*self.tol:
            raise RuntimeError(f"OZ response relative residual {rel} exceeds tolerance")
        self.residual = max(self.residual, rel)
        return x

    def adjoint(self, wc, wh):
        # A^T lambda = wc + chi^T wh; B^T chi^T = I - shift B^T.
        rhs = wh + self.apply(wc-self.shift*wh, True)
        return self.scale*self.solve(rhs, True)

    def tangent(self, db, slope):
        y = self.solve(self.scale*slope*db)
        dc = self.apply(y)
        return dc, db + y - (1+self.shift)*dc


def _packing_coefficients(work, bulk, pressure, tag_moment, tag_volume, second):
    """Derivatives of -Wm(M) and -Ws(V), away from scalar branch points."""
    rho = bulk.sites[0].bulk_density / bulk.multiplicities[0]
    k = bulk.compressibility
    pm = .5*_KB*bulk.temperature*(1/k - rho)
    ps = pressure - pm
    v = -k*work.direct_moment
    if second and v == 0. and pm:
        raise ValueError("Packing Hessian undefined at the volume clamp")
    first = curvature = 0.
    if v > 0.:
        x = rho*v
        first = pm*k*(-expm1(-x) + x*exp(-x))
        curvature = -pm*k*k*rho*(2-x)*exp(-x)
    ratio = rho*k*(1-tag_moment)
    if work.entropy_volume == tag_volume and ps and ratio != 1:
        raise ValueError("Packing derivative undefined at the tagged-volume kink")
    return first, curvature, -ps/(ratio if work.entropy_volume > tag_volume else 1.)


def _state(q, bulk, wca, density, inverse, shift, second, tol, maxiter, *,
           charged, pse2=False, raw=1., moment=0., curvature=0., volume=0.):
    """Differentiate raw*F + f(M) + volume*V with f'=moment, f''=curvature."""
    sites = bulk.sites
    thermal = _KB*bulk.temperature
    dv = q.grid_spacing**3
    rho = np.array([s.bulk_density for s in sites])[:, None]
    cells = q.grid_points**3
    mass = np.broadcast_to(rho*dv, (len(sites), cells)).ravel()
    g = (density.reshape(-1, cells)/rho).ravel()
    slope = np.minimum(g, 1.)
    if pse2:
        high = g > 1.
        slope[high] = np.sqrt(2*g[high]-1)
    solver = _Response(inverse, shift, slope, tol, maxiter)
    weight = raw*mass*g
    adjoint = None
    if moment or volume:
        wh = np.zeros_like(weight)
        if volume:
            fractions = rho/rho.sum()
            mean = (fractions*g.reshape(-1, cells)).sum(axis=0)
            depleted = (mean > 0) & (mean < 1)
            d = mean[depleted]
            # At numerically empty cells the closure and both derivatives
            # vanish. Evaluate log(g) only in representable depleted cells.
            wh.reshape(-1, cells)[:, depleted] = (
                2*volume*dv*fractions*(np.log(d)+1-d))
        adjoint = solver.adjoint(moment*mass, wh)
        weight -= slope*adjoint/thermal

    u, hess, tail_g, tail_H = _potentials(
        q, sites, wca, charged, weight.reshape(-1, cells), second)
    tail_factor = raw - moment/thermal
    grad = u @ weight + tail_factor*tail_g
    if not second:
        return grad, None, solver.residual

    # Stationarity removes all second-order correlation solves. A single
    # adjoint supplies the contractions with d²c in the nonstationary terms.
    hess += tail_factor*tail_H
    da = np.empty_like(u)
    dmoment = np.empty(len(grad))
    for i, row in enumerate(u):
        dc, da[i] = solver.tangent(-row/thermal, slope)
        dmoment[i] = mass @ dc - tail_g[i]/thermal
    dh = da*slope
    hess += raw*((dh*mass) @ u.T)
    if adjoint is not None:
        if not pse2 and np.any((g == 1.) & (adjoint != 0.) & np.any(da != 0., axis=0)):
            raise ValueError("KH moment Hessian undefined at a closure switch")
        hpp = np.where(g < 1., g, float(pse2))
        hess += (da*(adjoint*hpp)) @ da.T
        hess += curvature*np.outer(dmoment, dmoment)
    if volume:
        # Form (dg/sqrt(g))² instead of (dg)²/g to avoid overflow/underflow.
        dg = (dh.reshape(len(grad), -1, cells)*fractions).sum(axis=1)[:, depleted]
        z = dg/np.sqrt(d)
        hess += 2*volume*dv*((z*(1-d)) @ z.T)
    return grad, hess, solver.residual


def oz_derivatives(request, bulk, *, model='kh', wca_sites=(), tagged_moment=None,
                   tagged_entropy_volume=None, order=2, shift=.25, fp32_history=True,
                   response_tol=1e-10, maxiter=400):
    """Differentiate a periodic solvation energy at fixed grid and atom parameters.

    Supply the Kokkos KH *energy* request used by oz_periodic_work and its
    original pure-solvent Amber XVV. Select 'kh', 'pc+' or 'cycle'; only
    'cycle' requires the two solvent tags. No displaced states are used.
    Set order=1 to omit the Hessian and all coordinate tangent solves.
    Gradients/Hessians exclude intramolecular and electronic relaxation terms.
    The host Hessian needs O(3*N*sites*grid_points**3) working memory.
    """
    if model not in ('kh', 'pc+', 'cycle'):
        raise ValueError("model must be 'kh', 'pc+' or 'cycle'")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    if not 0 < response_tol < 1 or not isinstance(maxiter, int) or maxiter <= 0:
        raise ValueError("Require 0 < response_tol < 1 and a positive integer maxiter")
    cycle = model == 'cycle'
    if cycle and (tagged_moment is None or tagged_entropy_volume is None):
        raise ValueError("The packing cycle requires both solvent tags")
    if not hasattr(_native, '_oz_response_fields'):
        raise RuntimeError("This build does not provide periodic OZ response fields")
    wca = tuple(wca_sites)
    c, full, off, packing, inverse = _native._oz_response_fields(
        request, bulk, wca, cycle, shift, fp32_history)
    n, s = request.grid_points, len(bulk.sites)
    inverse = inverse.reshape(s, s, n, n, n//2+1)
    args = (request, bulk, wca)
    settings = (inverse, shift or .25, order == 2, response_tol, maxiter)
    energy = c.charged.energy
    defect = c.charged.residual
    pk = 0.
    if model != 'kh':
        pressure = sk.oz_pressure(bulk, energy, c.charged.direct_moment)
        energy = pressure.pcplus
        pk = pressure.excess_pressure*bulk.compressibility

    if not cycle:
        grad, hess, residual = _state(
            *args, full, *settings, charged=True, moment=pk)
    else:
        energy = c.evaluate(bulk, tagged_moment, tagged_entropy_volume)
        defect = max(defect, c.uncharged.residual, c.packing.residual)
        a, b, v = _packing_coefficients(c.packing, bulk, pressure.excess_pressure,
                                        tagged_moment, tagged_entropy_volume, order == 2)
        grad, hess, residual = _state(*args, packing, *settings, charged=False,
                                      pse2=True, moment=a, curvature=b, volume=v)
        # Identical L and Q cancel exactly if no charges interact.
        if full.size:
            for density, sign in ((full, 1.), (off, -1.)):
                g, h, r = _state(*args, density, *settings, charged=sign > 0,
                                  raw=sign, moment=sign*pk)
                grad += g
                if order == 2:
                    hess += h
                residual = max(residual, r)
    if hess is not None:
        hess = .5*(hess+hess.T)
    return OzDerivatives(energy, grad.reshape(-1, 3), hess, defect, residual)
