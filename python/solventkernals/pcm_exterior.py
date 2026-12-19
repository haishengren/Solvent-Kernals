"""Exterior Dirichlet energy and fixed-geometry AO response for a union-of-spheres IEF-PCM cavity.

The continuous shell and flux functionals bracket the exact missing self-energy.
Finite quadrature gives estimates, not certified bounds. Inputs and outputs are
in atomic units. The scalar diagnostics are independent of the prepared AO map.
"""

from dataclasses import dataclass

import numpy as np
from pyscf.dft import gen_grid, numint


@dataclass(frozen=True)
class ExteriorEnergy:
    escaped_electrons: float
    shell_hartree: float  # signed correction using one potential per distance
    flux_hartree: float  # signed correction from independent normal fluxes


def _rays(centres, radii, angular_order):
    grid = gen_grid.MakeAngularGrid(gen_grid.LEBEDEV_ORDER[angular_order])
    if np.any(grid[:, 3] <= 0):
        raise ValueError("Exterior quadrature needs positive Lebedev weights")
    directions = grid[:, :3]
    for i, (origin, R) in enumerate(zip(centres, radii, strict=True)):
        others = np.arange(len(radii)) != i
        displacement = centres[others] - origin
        dr = radii[others] - R
        # On the ray x=origin+(R+d)u the nearest surface changes when
        # |x-c_j|=R_j+d. Once another sphere wins it remains closer.
        stop = np.full(len(grid), np.inf)
        for v, diff in zip(displacement, dr, strict=True):
            length = np.linalg.norm(v)
            if length <= diff:
                if length == 0 and diff == 0:
                    raise ValueError("Duplicate cavity spheres")
                stop[:] = 0
                break
            if length <= -diff:
                continue
            den = 2 * (directions @ v + diff)
            active = den > 0
            stop[active] = np.minimum(
                stop[active], (length**2 - diff**2) / den[active] - R
            )
        exposed = stop > 0
        if np.any(exposed):
            yield (
                origin,
                R,
                directions[exposed],
                4 * np.pi * grid[exposed, 3],
                stop[exposed],
            )


def _mesh(mol, radii_table, epsilon, step_bohr, depth_bohr):
    if not (
        epsilon >= 1
        and np.isfinite(step_bohr)
        and np.isfinite(depth_bohr)
        and depth_bohr > 0
        and step_bohr > 0
    ):
        raise ValueError("Invalid dielectric or radial mesh")
    centres = mol.atom_coords()
    z = mol.atom_charges()
    if mol.has_ecp() or np.any(z <= 0):
        raise ValueError("Exterior quadrature requires real all-electron centres")
    radii = np.asarray(radii_table, dtype=float)[z]
    if not np.all(np.isfinite(radii) & (radii > 0)):
        raise ValueError("Invalid sphere radii")
    count = int(np.ceil(depth_bohr / step_bohr))
    step = depth_bohr / count
    return centres, radii, count, step


def _tail_norm(radius, weight, end, depth, reference):
    """Gradient norm squared of (reference+depth)/(reference+d) beyond depth.

    Integrate the spherical Jacobian (radius+d)^2 along each exposed ray,
    including rays with no finite end. This enforces a decaying potential
    rather than implicitly extending the last node's value to infinity.
    """
    t = reference + depth
    delta = radius - reference

    def primitive(x):
        inv = 1.0 / (reference + x)
        return inv * (1 + delta * inv + (delta * inv) ** 2 / 3)

    return t * t * (weight @ (primitive(depth) - primitive(np.maximum(depth, end))))


@dataclass(frozen=True)
class ExteriorMesh:
    """Radial integration settings (bohr) for the exterior Dirichlet projection."""

    angular_order: int = 17
    step_bohr: float = 0.125
    depth_bohr: float = 8.0

    def build(self, mol, radii_table, epsilon):
        """Return low-rank factors L such that the correction is -||L D||²/2."""
        depth_bohr = self.depth_bohr
        centres, radii, count, step = _mesh(
            mol, radii_table, epsilon, self.step_bohr, self.depth_bohr
        )
        # Compact the live rays of all spheres before the AO matrix products.
        rays = [
            (origin + radius * u, u, np.full(len(w), radius), w, end)
            for origin, radius, u, w, end in _rays(centres, radii, self.angular_order)
        ]
        if not rays:
            raise ValueError("No exposed quadrature points for the exterior mesh")
        start, u, radius, w, end = (np.concatenate(x) for x in zip(*rays, strict=True))
        tail = _tail_norm(radius, w, end, depth_bohr, radii.max())
        factors = np.empty((count, mol.nao, mol.nao))
        jump = np.zeros(count)
        beyond = np.zeros((mol.nao, mol.nao))
        # At shell j the integrated exterior charge is step * (all farther
        # shells) + the first moment within j. All are linear AO observables.
        for j in reversed(range(count)):
            left = j * step
            live = end > left
            dr = np.minimum(end[live] - left, step)
            a = radius[live] + left
            volume = w[live] @ (dr * (a * a + a * dr + dr**2 / 3))
            if volume <= 0:
                factors[j] = 0.0
                continue
            jump[j] = step / np.sqrt(volume)
            mid = start[live] + u[live] * (left + 0.5 * dr[:, None])
            weight = w[live] * dr * (a + 0.5 * dr) ** 2
            ao = numint.eval_ao(mol, mid)
            mass = ao.T @ (weight[:, None] * ao)
            # Only clipped rays need a second contraction.
            moment = 0.5 * step * mass
            clipped = dr < step
            if np.any(clipped):
                block = ao[clipped]
                dw = 0.5 * weight[clipped] * (dr[clipped] - step)
                moment += block.T @ (dw[:, None] * block)
            factors[j] = (step * beyond + moment) * np.sqrt(
                4 * np.pi * (1 - 1 / epsilon) / volume
            )
            beyond += mass
        if not np.isfinite(factors).all():
            raise ArithmeticError("Nonfinite exterior response")
        # Whiten the diagonal shell metric plus the rank-one cost of the
        # exterior tail. The same inverse square root acts on every AO pair.
        factors = factors.reshape(count, -1)
        t = np.sqrt(1 + tail * (jump @ jump))
        projection = jump @ factors
        factors -= (tail / (t * (t + 1))) * jump[:, None] * projection
        return factors


def exterior_energy(
    mol, dm, radii_table, epsilon, *, angular_order=17, step_bohr=0.125, depth_bohr=8.0
):
    """Estimate outlying-charge corrections for one spin-summed real AO density.

    radii_table is indexed by nuclear charge and specified in bohr. Use the
    same atom-centred sphere radii as the electrostatic calculation. Refine
    angular_order, step_bohr and depth_bohr for diffuse or anisotropic densities.
    """
    centres, radii, count, step = _mesh(
        mol, radii_table, epsilon, step_bohr, depth_bohr
    )
    dm = np.asarray(dm)
    if (
        dm.shape != (mol.nao, mol.nao)
        or not np.isrealobj(dm)
        or not np.isfinite(dm).all()
    ):
        raise ValueError("Expected one finite real total AO density matrix")
    left = step * np.arange(count)
    volume = np.zeros(count)
    charge = np.zeros(count)
    first = np.zeros(count)
    flux = tail = 0.0
    for origin, R, u, w, end in _rays(centres, radii, angular_order):
        tail += _tail_norm(R, w, end, depth_bohr, radii.max())
        dr = np.clip(end[:, None] - left, 0, step)
        a = R + left
        b = a + dr
        points = origin + u[:, None, :] * (a + 0.5 * dr)[:, :, None]
        live = dr > 0
        points = points[live]
        rho = np.empty(len(points))
        for start in range(0, len(points), 4096):
            sl = slice(start, start + 4096)
            ao = numint.eval_ao(mol, points[sl])
            rho[sl] = np.einsum("ij,ij->i", ao @ dm, ao)
        if not np.all(np.isfinite(rho)) or rho.min() < -1e-10:
            raise ValueError("Invalid electron density outside cavity")
        # Approximate the radial charge per unit solid angle by a constant
        # on each clipped interval. Integrate both quadratic forms exactly
        # for that representation.
        rate = np.zeros_like(dr)
        rate[live] = rho * ((a + 0.5 * dr)[live] ** 2)
        mass = rate * dr
        volume += w @ (dr * (a * a + a * dr + dr * dr / 3))
        charge += w @ mass
        first += w @ (mass * dr * 0.5)
        beyond = np.cumsum(mass[:, ::-1], axis=1)[:, ::-1] - mass
        log = np.log1p(dr / a)
        integral = (
            beyond**2 * dr / (a * b)
            + 2 * beyond * rate * (dr / a - log)
            + rate**2 * (b * b / a - a - 2 * b * log)
        )
        flux += w @ integral.sum(axis=1)
    beyond = np.cumsum(charge[::-1])[::-1] - charge
    active = volume > 0
    moment = step * beyond[active] + first[active]
    area = volume[active]
    # Sherman-Morrison for diag(volume) + tail * step^2 * 11^T.
    shell = np.sum(moment**2 / area) - (
        tail
        * (step * np.sum(moment / area)) ** 2
        / (1 + tail * step**2 * np.sum(1 / area))
    )
    factor = -2 * np.pi * (1 - 1 / epsilon)
    return ExteriorEnergy(
        float(charge.sum()), float(factor * shell), float(factor * flux)
    )
