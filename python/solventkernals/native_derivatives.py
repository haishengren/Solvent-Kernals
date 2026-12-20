"""Analytic Cartesian derivatives of fixed-charge hard-sphere PCM and SMD.

The dense response is intended for small to moderate surfaces. All expressions
are local to an unchanged cavity topology; coordinate differences are not used.
The CDS function also accepts a PySCF Mole and returns PySCF atomic units.
"""
from functools import lru_cache
from math import acos, atan2, cos, exp, hypot, pi, sin, sqrt, tau
from typing import NamedTuple

import numpy as np

import libsolvent as sk

_I = np.eye(3)
_EV_PER_CAL = 0.0433641042418 / 1000.


def _pair_block(h, i, j, k, block):
    """Accumulate a mixed block in (x_j - x_i, x_k - x_i) coordinates."""
    h[j, :, k, :] += block
    h[i, :, k, :] -= block
    h[j, :, i, :] -= block
    h[i, :, i, :] += block


class _Jet:
    """Scalar value with Cartesian gradient and Hessian for COT products."""

    def __init__(self, value, grad, hess):
        self.v, self.g, self.h = value, grad, hess

    def __add__(self, other):
        if not isinstance(other, _Jet):
            return _Jet(self.v + other, self.g, self.h)
        return _Jet(self.v + other.v, self.g + other.g, self.h + other.h)

    __radd__ = __add__

    def __mul__(self, other):
        if not isinstance(other, _Jet):
            return _Jet(self.v * other, self.g * other, self.h * other)
        cross = np.outer(self.g, other.g)
        return _Jet(self.v * other.v, self.g * other.v + other.g * self.v,
                    self.h * other.v + other.h * self.v + cross + cross.T)

    __rmul__ = __mul__

    def __pow__(self, p):
        # A zero contact sum is identically flat, including at smooth cutoffs.
        if self.v == 0:
            return self
        first = p * self.v**(p - 1.)
        return _Jet(self.v**p, first * self.g,
                    first * self.h + (p - 1.) * first * np.outer(self.g / self.v, self.g))


def _constant(x, value=0.):
    return _Jet(value, np.zeros(x.size), np.zeros((x.size, x.size)))


def _cot(x, i, j, reference, width=.30):
    """Directed contact-order term and its radial pullback."""
    r = x[j] - x[i]
    d = np.linalg.norm(r)
    t = d - (reference + width)
    if t >= 0 or reference == 0:
        return 0.
    v = exp(width / t)
    if v == 0:
        return 0.
    first = -v * width / t**2
    second = v * (width**2 / t**4 + 2. * width / t**3)
    e = r / d
    jet = _constant(x, v)
    jet.g.reshape(-1, 3)[[j, i]] = [first*e, -first*e]
    _pair_block(jet.h.reshape(len(x), 3, len(x), 3), i, j, j,
                _I * (first/d) + (second-first/d) * np.outer(e, e))
    return jet


def _tensions(x, z, bonds, card):
    """Intrinsic CDS coefficients in cal/mol/Å², as in models.cpp."""
    water = card.name.strip().lower() in ('water', 'h2o')
    n = card.smd_refractive_index
    a, b = card.smd_hbond_acidity, card.smd_hbond_basicity
    if water:
        base = {1: 48.69, 6: 129.74, 9: 38.18, 16: -9.10, 17: 9.82, 35: -8.72}
        gamma = 0.
    else:
        base = {6: 58.10*n + 48.10*a + 32.87*b, 7: 32.62*n,
                8: -17.56*n + 193.06*a - 43.79*b, 14: -18.04*n,
                16: -33.17*n, 17: -24.31*n, 35: -35.42*n}
        gamma = (.35*card.smd_macroscopic_surface_tension - 4.19*card.smd_aromaticity**2
                 - 6.68*card.smd_halogenicity**2)
    pairs = {
        (6, 6): (-72.95 if water else -62.05*n, 1.84, .30),
        (1, 6): (-60.77 if water else -36.37*n, 1.55, .30),
        (1, 8): (0. if water else -19.39*n, 1.55, .30),
        (8, 6): (68.69 if water else -15.70*n + 95.99*a, 1.33, .10),
        (8, 7): (121.98 if water else 79.13*b, 1.50, .30),
        (8, 8): (0. if water else -128.16*b, 1.80, .30),
        (8, 15): (68.85 if water else 0., 2.10, .30),
    }
    # The N-C branch uses generic carbon contacts, even for carbonyl oxygen.
    generic = {1: 1.55, 6: 1.84, 7: 1.84, 8: 1.84, 9: 1.84, 16: 2.20,
               17: 2.10, 35: 2.30, 15: 2.20, 53: 2.60}
    connected = {frozenset((b.first, b.second)) for b in bonds}
    neighbors = [[j for j in range(len(x)) if j != i and
                  (not connected or frozenset((i, j)) in connected) and
                  np.linalg.norm(x[i] - x[j]) <= 3.05] for i in range(len(x))]
    for i, zi in enumerate(z):
        tension = _constant(x, base.get(zi, 0.) + gamma)
        for j in neighbors[i]:
            term = pairs.get((zi, z[j]))
            if term is not None and term[0] != 0.:
                tension += term[0] * _cot(x, i, j, term[1], term[2])
        if zi == 6 and not water:
            cn = sum(_cot(x, i, j, 1.84) for j in neighbors[i] if z[j] == 7)
            tension += (-99.76*n + 152.20*a) * cn**2
        if zi == 7:
            nc = triple = 0.
            for j in neighbors[i]:
                if z[j] == 6:
                    branch = sum(_cot(x, j, k, generic.get(z[k], 0.))
                                 for k in neighbors[j] if k != i)
                    nc += _cot(x, i, j, 1.84) * branch**2
                    triple += _cot(x, i, j, 1.225, .065)
            tension += (-48.22 if water else -41.*a) * nc**1.3
            if water:
                tension += 84.10 * triple
        yield tension


class _Cap(NamedTuple):
    atom: int
    r: np.ndarray        # neighbor minus owner
    d: float
    e: np.ndarray        # cap axis
    c: float             # cos(half-angle)
    s: float
    dc: np.ndarray       # derivative of c w.r.t. r
    de: np.ndarray       # derivative of e w.r.t. r


def _caps(i, x, radii):
    R = radii[i]
    caps = []
    for j, r in enumerate(x - x[i]):
        if j == i:
            continue
        d = np.linalg.norm(r)
        if min(abs(d - (R + radii[j])), abs(d - abs(R - radii[j]))) < 1.e-12:
            raise ValueError("SAS derivative undefined at a sphere tangency")
        if d < radii[j] - R:   # owner wholly buried
            return []
        if d > R + radii[j] or d < R - radii[j]:
            continue
        e = r / d
        c = (d*d + R*R - radii[j]**2) / (2.*R*d)
        caps.append(_Cap(j, r, d, e, c, sqrt(1.-c*c),
                         (1./R - c/d)*e, (_I - np.outer(e, e)) / d))
    return caps


def _visible_arcs(j, caps, u, v):
    """Exposed portions of circle j; each moving endpoint carries its other cap."""
    edges = []
    for k in caps:
        if k is j:
            continue
        a, b = j.s * (u @ k.e), j.s * (v @ k.e)
        height = k.c - j.c * (j.e @ k.e)
        amplitude = hypot(a, b)
        if abs(abs(height) - amplitude) < 1.e-12:
            raise ValueError("SAS derivative undefined at a circle tangency")
        if height > amplitude:
            continue
        if height < -amplitude:
            return
        center, angle = atan2(b, a), acos(height / amplitude)
        edges.extend([((center-angle) % tau, k), ((center+angle) % tau, k)])
    if not edges:
        yield 0., tau, None, None
        return
    edges.sort(key=lambda item: item[0])
    edges.append((edges[0][0] + tau, edges[0][1]))
    for (lo, left), (hi, right) in zip(edges, edges[1:]):
        mid = (lo + hi) / 2.
        n = j.c * j.e + j.s * (u*cos(mid) + v*sin(mid))
        if all(k is j or n @ k.e <= k.c for k in caps):
            if hi - lo < 1.e-12:
                raise ValueError("SAS derivative undefined at a multiple vertex")
            yield lo, hi, left, right


def _area(i, x, radii, value):
    """Differentiate exact SAS boundary integrals, including vertex motion."""
    result = _constant(x, value)
    g = result.g.reshape(-1, 3)
    h = result.h.reshape(len(x), 3, len(x), 3)
    R = radii[i]
    caps = _caps(i, x, radii)
    for j in caps:
        u = np.cross(_I[np.argmin(abs(j.e))], j.e)
        u /= np.linalg.norm(u)
        v = np.cross(j.e, u)
        factor = R*R / j.d

        def normal_derivative(span, tangent):
            # Parallel transport in the plane normal to e: dT = -e(T.de).
            return (np.outer(span*j.e - j.c/j.s*tangent, j.dc) + span*j.c*j.de
                    - j.s*np.outer(j.e, tangent @ j.de))

        for lo, hi, left, right in _visible_arcs(j, caps, u, v):
            span, mid = hi-lo, (hi+lo)/2.
            tangent = (u*cos(mid) + v*sin(mid)) * (2.*sin(span/2.) if left else 0.)
            integral = span*j.c*j.e + j.s*tangent
            grad = factor * (span*j.r/R - integral)
            g[j.atom] += grad
            g[i] -= grad
            block = (factor * (span*_I/R - normal_derivative(span, tangent))
                     - np.outer(grad, j.e)/j.d)
            for angle, k, sign in ((lo, left, -1.), (hi, right, 1.)):
                if k is None:
                    continue
                # Differentiate the endpoint equation n(theta).e_k = c_k.
                t = u*cos(angle) + v*sin(angle)
                n = j.c*j.e + j.s*t
                denom = j.s * ((v*cos(angle) - u*sin(angle)) @ k.e)
                endpoint = (sign*factor/denom) * (j.r/R - n)
                block -= np.outer(endpoint, k.e @ normal_derivative(1., t))
                _pair_block(h, i, j.atom, k.atom, np.outer(endpoint, k.dc - n @ k.de))
            _pair_block(h, i, j.atom, j.atom, block)
    return result


@lru_cache(maxsize=102)
def _vdw(z):
    # Query the production table through the isolated-atom, zero-probe SAS.
    atom = sk.Atom(int(z), 0., 1.5, sk.Vec3(0., 0., 0.))
    area = sk.SmdCdsPlan(sk.Molecule([atom]), 0.).atom_areas[0]
    return round(sqrt(area / (4.*pi)), 12)


def _coordinates(molecule):
    atoms = molecule.atoms
    x = np.array([a.position.as_tuple() for a in atoms])
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite, nonempty molecular coordinates')
    for i, r in enumerate(x):
        if np.any(np.linalg.norm(x[:i] - r, axis=1) <= 1.e-8):
            raise ValueError('Coincident centers are not supported')
    return x, [a.atomic_number for a in atoms]


def _cds(molecule, card):
    x, z = _coordinates(molecule)
    plan = sk.SmdCdsPlan(molecule, card.smd_probe_radius)
    energy = plan.evaluate(card).energy
    radii = np.array([_vdw(a) + card.smd_probe_radius for a in z])
    result = _constant(x)
    for i, (area, sigma) in enumerate(zip(plan.atom_areas, _tensions(x, z, molecule.bonds, card))):
        result += _area(i, x, radii, area) * sigma
    result *= _EV_PER_CAL
    if not np.isclose(result.v, energy, rtol=1.e-11, atol=1.e-13):
        raise ValueError("CDS parameters do not match the native intrinsic model")
    return energy, result.g.reshape(x.shape), .5 * (result.h + result.h.T)


def smd_cds_derivatives(mol, card):
    """Return intrinsic CDS (E, gradient, Hessian) for a PySCF Mole.

    Pass a native solvent card or its name. Units are Hartree and bohr; array
    shapes are (natm, 3) and (natm, natm, 3, 3). As in PreparedSMD, contacts
    are inferred from element identities and interatomic distances.
    """
    from pyscf import gto
    from pyscf.data.radii import BOHR
    if isinstance(card, str):
        card = sk.solvent_parameters(card)
    atoms = []
    for i, xyz in enumerate(mol.atom_coords(unit='Angstrom')):
        z = gto.charge(mol.atom_symbol(i))
        if z <= 0:
            raise ValueError("SMD CDS requires real atoms, not ghost centers")
        atoms.append(sk.Atom(z, 0., 1.5, sk.Vec3(*xyz)))
    e, g, h = _cds(sk.Molecule(atoms), card)
    h = h.reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
    return e/sk.EV_PER_HARTREE, g*(BOHR/sk.EV_PER_HARTREE), h*(BOHR**2/sk.EV_PER_HARTREE)


def _surface(request, x, z):
    """Generate Fibonacci tesserae and the active mask at the reference geometry."""
    card = request.solvent
    count = request.surface_points_per_atom
    if count < 1:
        raise ValueError('Positive surface_points_per_atom required')
    if request.model == sk.ModelKind.SMD:
        # Intrinsic Coulomb radii that differ from the CDS table (geometry.cpp).
        special = {6: 1.85, 7: 1.89, 8: 1.52 + 1.80*max(0., .43-card.smd_hbond_acidity),
                   9: 1.73, 14: 2.47, 15: 2.12, 16: 2.49, 17: 2.38, 35: 3.06}
        radii = np.array([special[a] if a in special else _vdw(a) for a in z])
    else:
        radii = np.array([a.radius + card.probe_radius for a in request.molecule.atoms])
    if not np.all(np.isfinite(radii) & (radii > 0.)):
        raise ValueError('Positive finite surface radii required')
    k = np.arange(count)
    y = 1. - 2.*(k + .5)/count
    r, theta = np.sqrt(1. - y*y), pi*(3.-sqrt(5.))*k
    directions = np.column_stack((r*np.cos(theta), y, r*np.sin(theta)))
    owner = np.repeat(np.arange(len(x)), count)
    normal = np.tile(directions, (len(x), 1))
    p = x[owner] + radii[owner, None]*normal
    active = np.ones(len(p), dtype=bool)
    for a, center in enumerate(x):
        gap = np.linalg.norm(p - center, axis=1) - radii[a]
        if np.any((owner != a) & (abs(gap) < 1.e-12)):
            raise ValueError('Tessera on the hard-sphere visibility boundary')
        active &= (owner == a) | (gap > 0.)
    rad = radii[owner[active]]
    return p[active], normal[active], owner[active], rad, 4.*pi*rad**2/count


class _Pairs:
    """Pair kernels for moving point charges or translating surface elements."""

    def __init__(self, p, owner, x, other, natom, surface=False):
        self.owner = np.eye(natom)[owner]
        self.other = np.eye(natom)[other]
        self.r = p.T[:, :, None] - x.T[:, None, :]
        dist2 = np.einsum('aij,aij->ij', self.r, self.r)
        if surface:
            np.fill_diagonal(dist2, np.inf)  # diagonal self-terms are constant
        if np.any(dist2 <= 1.e-16):
            raise ValueError('Singular electrostatic kernel')
        self.inv = 1./np.sqrt(dist2)
        self.ds = -self.r * self.inv**3

    def double_layer(self, normals, areas):
        self.a = (normals*areas[:, None]).T[:, None, :]
        self.dot = np.sum(self.a*self.r, axis=0)
        self.db = (self.a - 3.*self.r*(self.dot*self.inv**2))*self.inv**3
        return self.dot*self.inv**3

    def action(self, derivative, vector, transpose=False):
        """Return (dK/dx) v or (dK/dx)^T v for all Cartesian directions."""
        left, right = self.owner, self.other
        if transpose:
            left, right = right, left
            derivative = -derivative.transpose(0, 2, 1)
        jac = (derivative @ vector)[:, :, None]*left - derivative @ (vector[:, None]*right)
        return jac.transpose(1, 2, 0).reshape(len(left), -1)

    def second(self, w_s, w_b=None):
        """Contract the Cartesian Hessian of S and B with fixed pair weights.

        Only one Cartesian block of the pair tensor is needed at a time.
        The incidence factors for an i-j pair form a graph Laplacian.
        """
        size = self.owner.shape[1]
        h = np.empty((size, 3, size, 3))
        w_s = w_s*self.inv**3
        if w_b is not None:
            w_b = w_b*self.inv**5
        for a in range(3):
            for b in range(a+1):
                ee = self.r[a]*self.r[b]*self.inv**2
                values = w_s*(3.*ee - (a == b))
                if w_b is not None:
                    mix = self.r[a]*self.a[b] + self.r[b]*self.a[a]
                    values += w_b*(self.dot*(15.*ee - 3.*(a == b)) - 3.*mix)
                sums = self.owner.T @ values @ self.other
                block = -(sums + sums.T)
                block[np.diag_indices(size)] -= block.sum(axis=1)
                h[:, a, :, b] = h[:, b, :, a] = block
        return h.reshape(3*size, 3*size)


def _electrostatic(request, x, z):
    from scipy.linalg import lu_factor, lu_solve
    n = len(x)
    eps = request.solvent.dielectric
    conductor = request.model == sk.ModelKind.COSMO
    p, normal, owner, radii, area = _surface(request, x, z)
    if eps == 1. or not len(p):
        return 0., np.zeros_like(x), np.zeros((x.size, x.size))
    charges = np.array([a.charge for a in request.molecule.atoms])
    fields = _Pairs(p, owner, x, np.arange(n), n)
    pairs = _Pairs(p, owner, p, owner, n, surface=True)
    potential = fields.inv @ charges
    dv = fields.action(fields.ds, charges)
    single = pairs.inv.copy()
    diagonal = 2.*np.sqrt(pi/area)
    np.fill_diagonal(single, diagonal)
    s_lu = lu_factor(single, overwrite_a=True)

    # S q = y. For IEF, (I - c B)y = (-f I + c B)V, with B = D A.
    # Solve all 3N first responses using the original LU factors.
    if conductor:
        scale = (1. - 1./eps)/(1. + request.solvent.cosmo_dielectric_offset/eps)
        y, dy = -potential, -dv
    else:
        scale = 1.
        f = (eps-1.)/(eps+1.)
        c = f/tau
        B = pairs.double_layer(normal, area)
        np.fill_diagonal(B, -.5*diagonal*area/radii)
        b_lu = lu_factor(np.eye(len(p)) - c*B, overwrite_a=True)
        y = lu_solve(b_lu, -f*potential + c*(B @ potential))
        dy = lu_solve(b_lu, -f*dv + c*(B @ dv + pairs.action(pairs.db, potential + y)))
    q = lu_solve(s_lu, y)
    dq = lu_solve(s_lu, dy - pairs.action(pairs.ds, q))
    energy = potential @ q
    gradient = q @ dv + potential @ dq

    # Adjoint contractions eliminate q'' and y''. The mixed terms are
    # symmetrized sums (one differentiated kernel and one first response).
    left = -q if conductor else lu_solve(s_lu, potential, trans=1)
    mixed = (dv - pairs.action(pairs.ds, left, transpose=True)).T @ dq
    if conductor:
        field_left, w_b = q - left, None
    else:
        lam = lu_solve(b_lu, left, trans=1)
        field_left = q - f*lam + c*(B.T @ lam)
        w_b = np.outer(c*lam, potential + y)
        mixed += pairs.action(pairs.db, c*lam, transpose=True).T @ (dv + dy)
    hessian = (mixed + mixed.T + fields.second(np.outer(field_left, charges))
               + pairs.second(-np.outer(left, q), w_b))
    factor = .5*14.3996454784255*scale
    return factor*energy, factor*gradient.reshape(n, 3), factor*hessian


def native_derivatives(request):
    """Return analytic (energy, gradient, Hessian) of fixed-charge solvation.

    The input is a SolvationRequest for hard-sphere IEFPCM, COSMO or intrinsic
    SMD. This function always evaluates all derivatives by dense collocation,
    independently of the solver and derivative-level settings. Arrays are
    (N,3) and (3N,3N) in atom-major order; units are eV and Å. Requires NumPy
    and SciPy. The request is not modified. No electronic relaxation is added.
    """
    if request.model not in (sk.ModelKind.IEFPCM, sk.ModelKind.COSMO, sk.ModelKind.SMD):
        raise ValueError('Select IEFPCM, COSMO or intrinsic SMD')
    if (request.continuum_cavity != sk.ContinuumCavity.HardSphere or
            request.use_density_cavity or request.use_density_isosurface or
            request.electron_density or request.electrostatic_sources):
        raise ValueError('Expected a hard-sphere cavity and fixed atomic charges')
    if not np.isfinite(request.solvent.dielectric) or request.solvent.dielectric < 1.:
        raise ValueError('Solvent dielectric must be finite and at least one')
    smd = request.model == sk.ModelKind.SMD
    if smd and (request.smd_radii_mode != sk.SmdRadiiMode.Intrinsic
                or not request.solvent.smd_parameterized):
        raise ValueError('SMD requires intrinsic radii and a parameterized solvent')
    x, z = _coordinates(request.molecule)
    e, g, h = _electrostatic(request, x, z)
    if smd:
        ec, gc, hc = _cds(request.molecule, request.solvent)
        e, g, h = e+ec, g+gc, h+hc
    if not (np.isfinite(e) and np.all(np.isfinite(g)) and np.all(np.isfinite(h))):
        raise ArithmeticError("Nonfinite solvation response")
    return float(e), g, h
