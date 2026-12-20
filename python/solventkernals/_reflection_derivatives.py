"""Fréchet derivatives of the real symmetric spatial PCM reflection operator."""
import numpy as np
from pyscf.data import radii
from scipy.special import roots_legendre, spherical_jn

from ._pcm_lengths import LENGTHS, SIZES


def _scalar_jet(card, lam):
    """f, df/dλ and d²f/dλ² for the same 96-point rule as _spatial_reflection.

    At fixed angular node k is proportional to 1/λ. Subscripts 1 and 2
    below mean D and D² with D = k d/dk, before applying the chain rule.
    """
    radius, span = SIZES[card.name]
    eps = card.dielectric
    optical = min(eps, card.smd_refractive_index**2)
    nodes, weights = roots_legendre(96)
    weights *= .5
    wave = (2*np.pi/radii.BOHR)/lam
    k = wave[:, None] / np.cos((1+nodes)*np.pi/4)

    x = k*span
    z = x*x
    small = z < 1.e-4
    dipole = np.empty_like(z)
    dipole[~small] = 6*(1-np.sinc(x[~small]/np.pi))/z[~small]
    dipole[small] = 1-z[small]/20+z[small]**2/840
    # D(j_l(x)/x^l) = -j_{l+1}(x)/x^{l-1}.
    d1 = -2*dipole + np.divide(6*spherical_jn(1, x), x, out=np.zeros_like(x), where=~small)
    d2 = -2*d1 - 6*spherical_jn(2, x)
    d1[small] = -z[small]/10 + z[small]**2/210
    d2[small] = -z[small]/5 + 2*z[small]**2/105

    y = k*radius
    ell = LENGTHS[card.name]*k
    quad = 15*spherical_jn(2, y)/(y*y)
    q1 = -15*spherical_jn(3, y)/y
    q2 = 2*q1 + 15*spherical_jn(4, y)
    w, w1, w2 = ell*quad, ell*(quad+q1), ell*(quad+2*q1+q2)

    bulk = optical + (eps-optical)*dipole + eps*w**2
    b1 = (eps-optical)*d1 + 2*eps*w*w1
    b2 = (eps-optical)*d2 + 2*eps*(w1*w1+w*w2)
    inv = (1/bulk) @ weights
    a1 = (-(b1/bulk)/bulk) @ weights
    a2 = ((2*(b1/bulk)**2-b2/bulk)/bulk) @ weights
    f = (1-inv)/(1+inv)
    f1 = -2*a1/(1+inv)**2
    f2 = (4*a1*a1/(1+inv)-2*a2)/(1+inv)**2
    return f, -f1/lam, (f2+f1)/lam**2


class Reflection:
    """Spectral f(B) for B = sqrt(A) S sqrt(A), before area rescaling.

    Inputs are real symmetric matrices. The spectrum must be positive.
    No eigenvector derivatives are needed, including within a multiple root.
    Time is cubic and storage is quadratic in the number of surface points.
    """

    def __init__(self, card, B):
        lam, u = np.linalg.eigh(np.asarray(B, dtype=float))
        if not lam[0] > 0:
            raise ValueError('Spatial screening requires a positive Coulomb layer')
        f, slope, curvature = _scalar_jet(card, lam)
        self._lam, self._u, self._curvature = lam, u, curvature
        self.value = (u*f) @ u.T

        gap = lam[:, None]-lam
        near = np.abs(gap) <= 1.e-4*np.maximum(lam[:, None], lam)
        self._reciprocal = np.divide(1., gap, out=np.zeros_like(gap), where=~near)
        # First divided difference: integrate the cubic Hermite interpolant
        # of f' over close intervals. At a repeat this is exactly f'.
        L = (f[:, None]-f)*self._reciprocal
        i, j = np.nonzero(near)
        L[i, j] = ((slope[i]+slope[j])*.5
                   + gap[i, j]*(curvature[j]-curvature[i])/12)
        self._L = L
        self._pairs = np.nonzero(np.triu(near))
        self._coefficients = {}

    def first(self, X):
        """Return Df[B](X)."""
        u = self._u
        return u @ (self._L*(u.T @ X @ u)) @ u.T

    def _divided(self, i, j):
        """f[λ_i, λ_j, λ_k] for close outer nodes and all middle nodes k."""
        lam, L, c = self._lam, self._L, self._curvature
        # Divide across the widest interval, irrespective of which two
        # nodes were supplied as outer indices. If all three coalesce,
        # the symmetric average gives f''/2 with O(gap²) error.
        a, b = lam[i, None]-lam, lam[j, None]-lam
        left = np.abs(a) >= np.abs(b)
        gap = np.where(left, a, b)
        num = L[i, j, None] - np.where(left, L[j], L[i])
        outer = lam[i, None]-lam[j, None]
        between = np.abs(outer) > np.abs(gap)
        gap = np.where(between, outer, gap)
        num = np.where(between, L[i]-L[j], num)
        limit = (c[i, None]+c[j, None]+c)/6
        scale = np.maximum(lam[i, None], lam[j, None])
        return np.divide(num, gap, out=limit, where=np.abs(gap) > 1.e-7*np.maximum(scale, lam))

    def second(self, X, Y):
        """Return D²f[B](X,Y) for symmetric directions X and Y."""
        u, L = self._u, self._L
        x = u.T @ X @ u
        y = u.T @ Y @ u
        # For separated outer nodes use (f[i,k]-f[k,j])/(λ_i-λ_j)
        # so two matrix products replace the three-index coefficient array.
        z = (L*x) @ y + (L*y) @ x
        result = (z-z.T)*self._reciprocal
        # Repeated or near-repeated outer nodes: evaluate only the affected
        # entries explicitly, in bounded blocks even for a scalar matrix.
        ii, jj = self._pairs
        block = min(len(u), max(1, (1 << 17)//len(u)))  # ~1 MiB per temporary
        for start in range(0, len(ii), block):
            i, j = ii[start:start+block], jj[start:start+block]
            coeff = self._coefficients.get(start)
            if coeff is None:
                coeff = self._divided(i, j)
                # Reuse geometry-only weights across all nuclear displacements.
                # Cap the cache at the size of L and the reciprocal matrix.
                if start+len(i) <= 2*len(u):
                    self._coefficients[start] = coeff
            v = np.einsum('ik,ik,ik->i', coeff, x[i], y[j])
            v += np.einsum('ik,ik,ik->i', coeff, y[i], x[j])
            result[i, j] = result[j, i] = v
        return u @ result @ u.T
