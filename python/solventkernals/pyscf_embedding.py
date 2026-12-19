"""Ground-state solvent embedding using real AO one-particle densities (Hartree)."""

from copy import copy
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True, eq=False)
class CasscfSeed:
    """Optimized restricted orbitals at a fixed molecule, geometry and active space."""

    mol: object
    coords: np.ndarray
    space: tuple
    coefficients: np.ndarray

    def _check(self, mol, overlap):
        if self.mol is not mol or not np.array_equal(self.coords, mol.atom_coords()):
            raise ValueError("CASSCF seed requires the same molecule and geometry")
        c = self.coefficients
        if c.shape[0] != overlap.shape[0] or not np.allclose(
            c.T @ overlap @ c, np.eye(c.shape[1]), rtol=0, atol=1e-8
        ):
            raise ValueError("CASSCF seed is not orthonormal in this AO basis")

    def active_overlap(self, other):
        """Smallest singular value of the two optimized active-space overlaps."""
        if self.space != other.space:
            raise ValueError("Different CASSCF active spaces")
        overlap = self.mol.intor_symmetric("int1e_ovlp")
        self._check(self.mol, overlap)
        other._check(self.mol, overlap)
        return _active_overlap(
            self.coefficients, other.coefficients, overlap, self.space
        )


def _active_overlap(left, right, overlap, space):
    core, size, _ = space
    active = slice(core, core + size)
    cross = left[:, active].T @ overlap @ right[:, active]
    return float(np.linalg.svd(cross, compute_uv=False)[-1])


@dataclass(frozen=True)
class EmbeddingResult:
    energy_hartree: float
    density_ao: np.ndarray
    applied_field_ao: np.ndarray
    cycles: int
    field_residual: float | None  # None for a deliberately frozen reference field
    min_active_overlap: float | None = None
    casscf_seed: CasscfSeed | None = None


def _scalar(value):
    v = np.asarray(value)
    if v.ndim or not np.isrealobj(v) or not np.isfinite(v):
        raise ValueError("Expected one finite real ground-state energy")
    return float(v)


def _matrix(value, shape, name):
    a = np.asarray(value)
    if (
        a.shape != shape
        or not np.isrealobj(a)
        or not np.isfinite(a).all()
        or not np.allclose(a, a.T, rtol=0, atol=1e-8)
    ):
        raise ValueError(f"Expected a finite real symmetric {name} in the AO basis")
    return np.array((a + a.T) * 0.5, dtype=float)


def _density(dm, overlap, electrons):
    a = np.asarray(dm)
    if a.shape == (2, *overlap.shape):
        a = a.sum(axis=0)
    d = _matrix(a, overlap.shape, "density")
    if abs(np.einsum("ij,ji", d, overlap) - electrons) > 1e-6:
        raise ValueError(
            "Wrong electron count: include core electrons and use an AO density"
        )
    return d


def embed(
    reference,
    response,
    method=None,
    *,
    frozen=False,
    field_tol=1e-8,
    max_cycle=30,
    field_diis=False,
    continue_casscf=False,
    casscf_seed=None,
):
    """Solve a ground state in a frozen or iterated solvent potential.

    reference: converged, undecorated PySCF HF/KS reference (not a scanner).
    response: fixed-geometry solvent with kernel(spin_summed_dm) -> (G, dG/dD),
        on the same molecule, both in Hartree. E.g. PreparedIEFPCM(mol).
        If present, embedding_kernel supplies the complete functional instead
        (PreparedSMD includes its density-independent CDS energy here).
    method: optional factory taking the field-polarized mean field and returning
        a fresh unsolved PySCF method, e.g. mp.MP2 or lambda mf: mcscf.CASCI(mf,2,2).
        Its make_rdm1(ao_repr=True) defines the feedback density. For MP2 and
        CCSD this is not an orbital-relaxed energy derivative.
    frozen: retain the tangent to G at the reference density; the electronic
        solver still responds to the field. No solvent energy is added twice.
    field_tol: maximum absolute AO field change (Hartree) at the final density.
    field_diis: extrapolate successive AO fields with PySCF DIIS. The raw
        fixed-point residual still determines convergence. No effect if frozen.
    continue_casscf: start each subsequent restricted CASSCF optimization from
        the previous optimized orbitals. The caller selects the initial space.
        This tracks a local branch and does not guarantee the lowest root.
    casscf_seed: result.casscf_seed from a previous tracked calculation on the
        same molecule. Also enables continuation and checks the first step.
    """
    if not reference.converged or getattr(reference, "with_solvent", None) is not None:
        raise ValueError("Use a converged reference without an attached solvent")
    if response.mol is not reference.mol:
        raise ValueError("Reference and solvent must share one PySCF molecule")
    if (
        not np.isfinite(field_tol)
        or field_tol <= 0
        or not isinstance(max_cycle, int)
        or max_cycle < 1
    ):
        raise ValueError("Invalid field tolerance or cycle limit")
    if casscf_seed is not None:
        if not isinstance(casscf_seed, CasscfSeed):
            raise ValueError("Expected a CasscfSeed from a tracked calculation")
        continue_casscf = True
    if continue_casscf and (frozen or method is None):
        raise ValueError("Orbital continuation requires an iterated CASSCF method")
    orbitals = space = min_overlap = None
    h0 = np.asarray(reference.get_hcore())
    overlap = reference.get_ovlp()
    if casscf_seed is not None:
        casscf_seed._check(reference.mol, overlap)
        orbitals, space = casscf_seed.coefficients, casscf_seed.space
    ne = reference.mol.nelectron
    guess = reference.make_rdm1()
    d0 = _density(guess, overlap, ne)

    kernel = getattr(response, "embedding_kernel", response.kernel)

    def evaluate(d):
        g, v = kernel(d)
        return _scalar(g), _matrix(v, overlap.shape, "potential")

    mixer = None
    if field_diis and not frozen:
        from pyscf.lib.diis import DIIS

        mixer = DIIS()
    g, field = evaluate(d0)
    for cycle in range(1, max_cycle + 1):
        # Give the host an ordinary electronic Hamiltonian. Never patch the
        # source reference or replace its checkpoint with a polarized state.
        mf = reference.copy()
        mf.chkfile = None
        mf.get_hcore = lambda *args, h=h0 + field, **kwargs: h
        mf.kernel(dm0=guess)
        if not mf.converged:
            raise RuntimeError("Mean-field solution failed in solvent field")
        guess = mf.make_rdm1()
        if method is None:
            e = _scalar(mf.e_tot)
            d = _density(guess, overlap, ne)
        else:
            task = method(mf)
            if (
                getattr(task, "with_solvent", None) is not None
                or task.mol is not mf.mol
                or getattr(task, "_scf", mf) is not mf
            ):
                raise ValueError(
                    "Use an unembedded method on the field-polarized reference"
                )
            if continue_casscf:
                from pyscf.mcscf.mc1step import CASSCF

                if not isinstance(task, CASSCF):
                    raise ValueError(
                        "Orbital continuation is for restricted CASSCF only"
                    )
                current = (task.ncore, task.ncas, task.nelecas)
                if space is not None and current != space:
                    raise ValueError("Changed active space during solvent iteration")
                space = current
                task.kernel(mo_coeff=None if orbitals is None else orbitals.copy())
                if orbitals is not None:
                    sigma = _active_overlap(orbitals, task.mo_coeff, overlap, space)
                    min_overlap = (
                        sigma if min_overlap is None else min(min_overlap, sigma)
                    )
                orbitals = task.mo_coeff.copy()
            else:
                task.kernel()
            if not getattr(task, "converged", True):
                raise RuntimeError("Correlated solution failed in solvent field")
            e = _scalar(task.e_tot)
            d = _density(task.make_rdm1(ao_repr=True), overlap, ne)
            if not getattr(task, "converged_lambda", True):
                raise RuntimeError("Correlated density equations failed")
        if frozen:
            return EmbeddingResult(
                e + g - np.einsum("ij,ji", field, d0), d, field, cycle, None
            )
        g, next_field = evaluate(d)
        error = next_field - field
        residual = float(np.max(abs(error)))
        if residual <= field_tol:
            seed = None
            if continue_casscf:
                orbitals.setflags(write=False)
                seed = CasscfSeed(
                    reference.mol, reference.mol.atom_coords().copy(), space, orbitals
                )
            # e already includes Tr(D V_applied). Replace that term with G[D].
            return EmbeddingResult(
                e + g - np.einsum("ij,ji", field, d),
                d,
                field,
                cycle,
                residual,
                min_overlap,
                seed,
            )
        if mixer is None:
            field = next_field
        else:
            # A common scale keeps DIIS independent of the units of the field.
            if cycle == 1:
                scale = residual
            field = _matrix(
                mixer.update(next_field, xerr=error / scale),
                overlap.shape,
                "DIIS field",
            )
    raise RuntimeError(
        f"Solvent field not converged after {max_cycle} cycles: {residual:.3e} Hartree"
    )


class _RISM:
    @staticmethod
    def _checked_request(request):
        import solventkernals as sk

        q = copy(request)
        if (
            q.model != sk.ModelKind.RISM3D
            or q.derivatives != sk.DerivativeLevel.Energy
            or q.parallel.backend != sk.ParallelBackend.Kokkos
            or q.rism_equation != sk.RismEquation.OrnsteinZernike
            or q.rism_closure != sk.RismClosure.KH
            or q.rism_long_range_treatment != sk.RismLongRangeTreatment.Disabled
            or q.solvent.rism_inverse_debye_length != 0
            or q.rism_apply_xvv_k0_correction
            or q.electron_density
            or q.electrostatic_sources
            or q.reaction_potential_points
        ):
            raise ValueError(
                "Expected a Kokkos unsplit KH energy request with atomic sources and no k0 shift or probes"
            )
        return q

    def __init__(self, mol, request):
        q = self._checked_request(request)
        self.mol = mol
        atoms = q.molecule.atoms
        xyz = np.array([[a.position.x, a.position.y, a.position.z] for a in atoms])
        z = mol.atom_charges()
        if (
            mol.has_ecp()
            or np.any(z <= 0)
            or not np.array_equal(z, [a.atomic_number for a in atoms])
            or not np.allclose(xyz, mol.atom_coords(unit="Angstrom"), atol=1e-7, rtol=0)
        ):
            raise ValueError(
                "Use identical all-electron geometries and atom order (request in angstrom)"
            )
        self._geometry = mol.atom_coords().copy()
        self._request = q
        self._overlap = mol.intor_symmetric("int1e_ovlp")

    def _density(self, dm):
        if not np.array_equal(self._geometry, self.mol.atom_coords()):
            raise ValueError("Rebuild the RISM coupling after a geometry change")
        return _density(dm, self._overlap, self.mol.nelectron)


class LowdinRISM(_RISM):
    """Use the converged unsplit 3D-RISM KH free energy with Löwdin charges.

    Supply an energy request on the same atom order and geometry, with fixed
    solute LJ parameters and a reciprocal solvent susceptibility. The caller
    initializes Kokkos. This adapter owns its request and geometry, not the
    runtime. No pressure, finite-box or periodic correction is added.
    """

    def __init__(self, mol, request):
        super().__init__(mol, request)
        self._request.reaction_potential_points = [
            a.position for a in self._request.molecule.atoms
        ]
        eig, u = np.linalg.eigh(self._overlap)
        if eig.min() <= 0:
            raise ValueError("Löwdin populations require positive definite AO overlap")
        self._root = (u * np.sqrt(eig)) @ u.T
        self._owner = np.repeat(
            np.arange(mol.natm), np.diff(mol.aoslice_by_atom()[:, 2:4], axis=1).ravel()
        )

    def kernel(self, dm):
        from libsolvent import EV_PER_HARTREE

        import solventkernals as sk

        d = self._density(dm)
        populations = np.einsum("ij,ij->i", self._root @ d, self._root)
        charges = self.mol.atom_charges() - np.bincount(
            self._owner, weights=populations, minlength=self.mol.natm
        )
        q = self._request
        atoms = q.molecule.atoms
        for a, charge in zip(atoms, charges, strict=True):
            a.charge = float(charge)
        q.molecule = sk.Molecule(atoms)
        result = sk.evaluate(q)
        if not result.converged or not result.residual <= q.convergence_threshold:
            raise RuntimeError(
                f"KH solvent failed to converge: residual {result.residual}"
            )
        phi = np.asarray(result.reaction_potential) / EV_PER_HARTREE
        # q_A = Z_A - Tr(D S^1/2 P_A S^1/2); transpose this same map.
        v = -(self._root * phi[self._owner]) @ self._root
        return result.energy / EV_PER_HARTREE, v


def _auxiliary_moments(aux, origin):
    """Analytic monopole and first moments for real spherical Gaussian shells."""
    if aux.cart:
        raise ValueError("Moment-constrained RI requires spherical auxiliary functions")
    moments = np.zeros((aux.nao, 4))
    loc = aux.ao_loc_nr()
    for k in range(aux.nbas):
        l = aux.bas_angular(k)
        if l > 1:
            continue
        exponents = aux.bas_exp(k)
        coeff = aux._libcint_ctr_coeff(k)
        norm = (np.pi / exponents) ** 1.5 / np.sqrt(4 * np.pi)
        block = moments[loc[k] : loc[k + 1]]
        if l == 0:
            block[:, 0] = norm @ coeff
            block[:, 1:] = block[:, 0, None] * (
                aux.atom_coord(aux.bas_atom(k)) - origin
            )
        else:
            # Integral of x^2 exp(-a r^2), with normalized real Y_1m.
            dip = (np.sqrt(3) * norm / (2 * exponents)) @ coeff
            block[:, 1:] = (dip[:, None, None] * np.eye(3)).reshape(-1, 3)
    return moments


def _coulomb_projection(mol, auxbasis, *, packed=None):
    """Fit AO products or a single packed density under four moment constraints."""
    from pyscf import df, lib
    from scipy.linalg import cho_factor, cho_solve

    if mol.cart:
        raise ValueError("Use spherical AOs for moment-constrained RI")
    aux = df.addons.make_auxmol(mol, auxbasis)
    centre = mol.atom_coords().mean(0)
    c = _auxiliary_moments(aux, centre)
    with mol.with_common_origin(centre):
        r = mol.intor_symmetric("int1e_r", comp=3)
    m = lib.pack_tril(np.concatenate((mol.intor_symmetric("int1e_ovlp")[None], r)))
    metric = cho_factor(aux.intor("int2c2e"), overwrite_a=True)
    j = cho_solve(metric, c)
    rhs = df.incore.aux_e2(mol, aux, intor="int3c2e", aosym="s2ij")
    if packed is not None:
        # One right-hand side for an energy-only calculation.
        rhs = packed @ rhs
        m = m @ packed
    x = cho_solve(metric, rhs.T, overwrite_b=True)
    x += j @ np.linalg.solve(c.T @ j, m - c.T @ x)
    if not np.allclose(c.T @ x, m, rtol=1e-9, atol=1e-9):
        raise ArithmeticError("Inaccurate auxiliary charge or dipole constraint")
    return aux, x


def _lattice(n, periodic):
    """Cell indices relative to the box centre, then optional open faces."""
    k = np.arange(n**3)
    points = np.column_stack((k % n, k // n % n, k // (n * n))) - (n - 1) * 0.5
    if periodic:
        # Order matches the C++ open-minus-wrapped Laplacian stencil.
        k = np.arange(18 * n * n)
        axis = k // (6 * n * n)
        layer = k // (n * n) % 3
        side = k // (3 * n * n) % 2
        a, b = k % n - (n - 1) / 2, k // n % n - (n - 1) / 2
        edge = (2 * side - 1) * ((n + 1) / 2 + layer)
        ghosts = np.column_stack(
            (
                np.where(axis == 0, edge, a),
                np.choose(axis, [a, edge, b]),
                np.where(axis == 2, edge, b),
            )
        )
        points = np.vstack((points, ghosts))
    return points


def _nuclear_potential(mol, points, width):
    from scipy.special import erf

    phi = np.zeros(len(points))
    for z, r in zip(mol.atom_charges(), mol.atom_coords(), strict=True):
        distance = np.linalg.norm(points - r, axis=1)
        term = np.full(len(points), 2 * width / np.sqrt(np.pi))
        np.divide(erf(width * distance), distance, out=term, where=distance > 0)
        phi += z * term
    return phi


class GridRISM(_RISM):
    """3D-RISM KH or PSE-2 with a Gaussian cell probe of the full solute potential.

    The request specifies the unsplit KH setup. Set closure="pse2" here to
    replace just the guest closure, including its uncharged and adjoint solves.
    The same packed AO integrals map solvent cell charges back to the Fock
    matrix. A positive ao_cache_mib limits persistent integrals; if the map
    does not fit, evaluate it in blocks. The caller owns the Kokkos runtime.
    Set auxbasis to a PySCF auxiliary basis name for a Coulomb fit preserving
    the charge and dipole of every AO product. The fit matrix is separate
    from the grid cache limit. For neutral solutes periodic=True includes
    the boundary and its transpose. wca_sites lists zero-based solvent site
    indices with repulsive-only WCA contacts instead of full LJ interactions.
    With exactly zero charge on every solvent site, the solvent field does not
    depend on the electronic density. Warm starts then reuse the solved field
    for unchanged contacts. Rebuild after changing basis or geometry.
    """

    def __init__(
        self,
        mol,
        request,
        *,
        ao_cache_mib=192,
        warm_start=True,
        auxbasis=None,
        periodic=False,
        wca_sites=(),
        closure="kh",
    ):
        from pyscf.data import radii

        super().__init__(mol, request)
        q = self._request
        n = q.grid_points
        if (
            n < 4
            or not np.isfinite(q.grid_spacing)
            or q.grid_spacing <= 0
            or q.solvent.rism_radial_susceptibility.sample_count == 0
        ):
            raise ValueError(
                "GridRISM requires a radial susceptibility and a valid grid"
            )
        if not np.isfinite(ao_cache_mib) or ao_cache_mib < 0:
            raise ValueError("Invalid AO integral cache budget")
        dx = q.grid_spacing / radii.BOHR
        centre = q.rism_grid_center
        self.wca_sites = tuple(wca_sites)
        if any(
            not isinstance(i, (int, np.integer))
            or not 0 <= i < len(q.solvent.rism_sites)
            for i in self.wca_sites
        ):
            raise ValueError("WCA site index out of range")
        if closure not in ("kh", "pse2"):
            raise ValueError("Use kh or pse2 for the solute closure")
        self._closure = closure
        self.periodic = periodic
        if periodic and (mol.charge != 0 or n < 8):
            raise ValueError(
                "Periodic GridRISM requires a neutral solute and at least eight cells per axis"
            )
        self._points = _lattice(n, periodic) * dx
        self._points += np.array([centre.x, centre.y, centre.z]) / radii.BOHR
        # The second central moment on each axis of a cell is dx^2/12.
        # A normalized exp(-alpha*r^2) probe has variance 1/(2*alpha).
        self._width = np.sqrt(6.0) / dx
        self._nuclear = _nuclear_potential(mol, self._points, self._width)
        self._projection = None
        per_point = mol.nao * (mol.nao + 1) * 4
        if auxbasis is not None:
            self._aux, self._projection = _coulomb_projection(mol, auxbasis)
            per_point = self._aux.nao * 8
        self._diagonal = np.cumsum(np.arange(1, mol.nao + 1)) - 1
        self._block_size = max(1, (16 * 1024**2) // per_point)
        self._cached = None
        # Neutral molecules with polar sites still require the full AO map.
        self._coupled = any(site.charge != 0 for site in q.solvent.rism_sites)
        if self._coupled and len(self._points) * per_point <= ao_cache_mib * 1024**2:
            self._cached = self._map(self._points)
        self.warm_start = warm_start
        self._previous = None
        self.iterations = self.adjoint_iterations = 0
        self.adjoint_residual = None
        self.direct_moment = None
        self.cubic_volume = None
        self._uncharged = None
        self._packing = None
        self._last_contacts = None

    @property
    def cache_bytes(self):
        """Bytes of retained grid and optional RI maps, excluding work arrays."""
        return (0 if self._cached is None else self._cached.nbytes) + (
            0 if self._projection is None else self._projection.nbytes
        )

    def _map(self, points):
        from pyscf import df, gto

        probes = gto.fakemol_for_charges(
            points, expnt=np.full(len(points), self._width**2)
        )
        if self._projection is not None:
            return gto.mole.intor_cross("int2c2e", self._aux, probes)
        probes.cart = self.mol.cart
        return df.incore.aux_e2(
            self.mol, probes, intor=self.mol._add_suffix("int3c2e"), aosym="s2ij"
        )

    def _blocks(self):
        if self._cached is not None:
            yield slice(None), self._cached
        else:
            for start in range(0, len(self._points), self._block_size):
                sl = slice(start, start + self._block_size)
                yield sl, self._map(self._points[sl])

    def potential(self, dm):
        """Gaussian-probed ESP in atomic units, x fastest, then optional ghosts."""
        from pyscf import lib

        d = self._density(dm)
        coefficients = lib.pack_tril(2 * d)
        coefficients[self._diagonal] *= 0.5
        if self._projection is not None:
            coefficients = self._projection @ coefficients
        phi = self._nuclear.copy()
        for sl, integrals in self._blocks():
            phi[sl] -= coefficients @ integrals
        return phi

    def _solve(self, dm, *, differentiate_moment=False):
        from libsolvent import EV_PER_HARTREE

        import solventkernals as sk

        last = self._last_contacts
        self._last_contacts = None
        contacts = (self.periodic, tuple(self.wca_sites))
        if self._coupled:
            phi = self.potential(dm) * EV_PER_HARTREE
        else:
            self._density(dm)  # preserve geometry and electron-count checks
            if self.warm_start and last == contacts and self._previous is not None:
                self._last_contacts = contacts
                return self._previous
            phi = np.zeros(len(self._points))
        solve = sk.oz_pse2_field if self._closure == "pse2" else sk.oz_kh_field
        state = solve(
            self._request,
            phi,
            self._previous if self.warm_start else None,
            periodic=self.periodic,
            wca_sites=self.wca_sites,
            differentiate_moment=differentiate_moment and self._coupled,
        )
        self.adjoint_iterations += state.adjoint_iterations
        self.adjoint_residual = (
            state.adjoint_residual if state.adjoint_iterations else None
        )
        self._previous = state if self.warm_start else None
        self.iterations += state.iterations
        self.direct_moment = state.direct_moment
        self.cubic_volume = state.cubic_volume
        self._last_contacts = contacts
        return state

    def insertion_correction(
        self,
        bulk,
        *,
        tagged_moment=None,
        tagged_uncharged_cubic_volume=None,
        tagged_entropy_volume=None,
    ):
        """Hartree offset for the last periodic raw energy, including LJ tail.

        Use after kernel or embed, once per final energy. The uncharged
        field is solved once per fixed contact selection. No change to the
        reaction potential or warm start. Single compact neutral solute only.
        To normalize excess site work, supply both solvent-only inputs: the
        full-LJ charged tag moment including its tail and the matched-contact
        uncharged tag cubic volume (angstrom cubed). For PSE-2 packing with
        KH charging, supply tagged_entropy_volume instead of the cubic
        volume. Both solvent-only tag calculations use KH.
        """
        from libsolvent import EV_PER_HARTREE

        ref, tail = self._insertion_reference(
            bulk, tagged_moment, tagged_uncharged_cubic_volume, tagged_entropy_volume
        )
        # Raw charged energy is already in the host total.
        return (
            ref.evaluate(tail.energy, self.direct_moment + tail.direct_moment)
            / EV_PER_HARTREE
        )

    def _insertion_reference(
        self, bulk, tagged_moment, tagged_uncharged_cubic_volume, tagged_entropy_volume
    ):
        import solventkernals as sk

        if not self.periodic:
            raise ValueError("Insertion correction requires a periodic GridRISM")
        contacts = (self.periodic, tuple(self.wca_sites))
        if self._last_contacts != contacts:
            raise RuntimeError("Evaluate a field with the current contacts first")
        if not np.array_equal(self._geometry, self.mol.atom_coords()):
            raise ValueError("Rebuild the RISM coupling after a geometry change")
        q = self._request
        s = q.solvent
        if (
            s.temperature != bulk.temperature
            or s.rism_compressibility != bulk.compressibility
            or len(s.rism_sites) != len(bulk.sites)
            or any(
                getattr(a, key) != getattr(b, key)
                for a, b in zip(s.rism_sites, bulk.sites, strict=True)
                for key in ("charge", "bulk_density", "lj_sigma", "lj_epsilon")
            )
        ):
            raise ValueError("Expected the same XVV as the GridRISM request")
        if tagged_entropy_volume is not None:
            if (
                self._closure != "kh"
                or tagged_moment is None
                or tagged_uncharged_cubic_volume is not None
            ):
                raise ValueError(
                    "Packing requires KH charging, a tag moment and only the entropy volume"
                )
            if self._packing is None or self._packing[0] != contacts:
                off = copy(q)
                atoms = off.molecule.atoms
                for atom in atoms:
                    atom.charge = 0.0
                off.molecule = sk.Molecule(atoms)
                pack = sk.oz_packing_cycle(off, self.wca_sites)
                tail = sk.oz_lj_tail(off, wca_sites=self.wca_sites)
                self._packing = contacts, pack, tail
            _, pack, tail = self._packing
            return pack.reference(bulk, tagged_moment, tagged_entropy_volume), tail
        if (tagged_moment is None) != (tagged_uncharged_cubic_volume is None):
            raise ValueError("Supply both tagged solvent inputs together")
        if self._uncharged is None or self._uncharged[0] != contacts:
            tail = sk.oz_lj_tail(q, wca_sites=self.wca_sites)
            if self._coupled:
                solve = sk.oz_pse2_field if self._closure == "pse2" else sk.oz_kh_field
                state = solve(
                    q,
                    np.zeros(len(self._points)),
                    periodic=True,
                    wca_sites=self.wca_sites,
                )
                moment, volume = state.direct_moment, state.cubic_volume
            else:
                moment, volume = self.direct_moment, self.cubic_volume
            self._uncharged = (contacts, tail, moment, volume)
        _, tail, moment, volume = self._uncharged
        args = (bulk, moment + tail.direct_moment, volume)
        if tagged_moment is None:
            ref = sk.OzInsertionReference(*args)
        else:
            ref = sk.OzInsertionReference.tagged(
                *args, tagged_moment, tagged_uncharged_cubic_volume
            )
        return ref, tail

    def insertion_response(
        self,
        bulk,
        *,
        tagged_moment=None,
        tagged_uncharged_cubic_volume=None,
        tagged_entropy_volume=None,
    ):
        """Return a periodic response including insertion work and its AO field.

        Use in place of this grid in embed. Do not add insertion_correction
        again. The wrapper shares this grid's geometry, caches and warm starts.
        See insertion_correction for the two mutually exclusive tag volumes.
        """
        if not self.periodic:
            raise ValueError("Insertion response requires a periodic GridRISM")
        return _InsertionResponse(
            self, bulk, tagged_moment, tagged_uncharged_cubic_volume, tagged_entropy_volume
        )

    def pair_fields(self, dm):
        """Solve periodic monomer fields at a fixed density for oz_pair_indirect."""
        from libsolvent import EV_PER_HARTREE

        import solventkernals as sk

        if not self.periodic or self._closure != "kh":
            raise ValueError("Pair fields require a periodic KH GridRISM")
        return sk.oz_pair_fields(
            self._request, self.potential(dm) * EV_PER_HARTREE, wca_sites=self.wca_sites
        )

    def fragment_insertion(self, bulk, dm, fragments):
        """Solve at dm; return pressure estimates in eV including the LJ tail.

        Use fixed neutral molecular fragments, numbered from zero in atom order.
        The host ensures neutral dissociation limits. Energy postprocessing only.
        """
        import solventkernals as sk

        if not self.periodic or self._closure != "kh":
            raise ValueError("Fragment insertion requires a periodic KH GridRISM")
        return sk.oz_field_fragment_insertion(
            bulk, self._request, self._solve(dm), fragments, wca_sites=self.wca_sites
        )

    def kernel(self, dm):
        from libsolvent import EV_PER_HARTREE

        state = self._solve(dm)
        return state.energy / EV_PER_HARTREE, self._pullback(state)

    def _pullback(self, state, slope=None):
        from pyscf import lib

        if not self._coupled:
            return np.zeros_like(self._overlap)

        charges = state.charge
        if slope is not None:
            charges += slope * state.moment_gradient
        packed = 0.0
        for sl, integrals in self._blocks():
            packed = packed - integrals @ charges[sl]
        if self._projection is not None:
            packed = self._projection.T @ packed
        return lib.unpack_tril(packed)


class _InsertionResponse:
    def __init__(self, grid, bulk, tagged_moment, tagged_volume, entropy_volume):
        self.mol = grid.mol
        self._grid = grid
        self._inputs = bulk, tagged_moment, tagged_volume, entropy_volume

    def kernel(self, dm):
        from libsolvent import EV_PER_HARTREE

        grid = self._grid
        state = grid._solve(dm, differentiate_moment=True)
        ref, tail = grid._insertion_reference(*self._inputs)
        energy = ref.evaluate(
            state.energy + tail.energy, state.direct_moment + tail.direct_moment
        )
        return energy / EV_PER_HARTREE, grid._pullback(state, ref.moment_slope)


def _prolong_esp(values):
    """Tensor Lagrange interpolation from n+8 centres to 2n+6 centres."""
    # Positions 2.25 and 2.75 between six equally spaced samples.
    nodes = np.arange(6)
    weights = np.array(
        [np.prod((2.25 - nodes[nodes != i]) / (i - nodes[nodes != i])) for i in nodes]
    )
    for axis in range(3):
        src = np.moveaxis(values, axis, 0)
        m = len(src) - 5
        dst = np.zeros((2 * m, *src.shape[1:]))
        for i, w in enumerate(weights):
            dst[::2] += w * src[i : i + m]
            dst[1::2] += w * src[5 - i : 5 - i + m]
        values = np.moveaxis(dst, 0, axis)
    return values


@dataclass(frozen=True)
class FrozenInsertion:
    """Corrected frozen-density energy in eV and both KH estimates (without tail)."""

    energy: float
    charged: object
    uncharged: object
    tail: object


class _FrozenGrid:
    # Atomic maps own a snapshot. AO maps also track a mutable PySCF molecule.
    mol = None

    def _check_geometry(self):
        if self.mol is not None and not np.array_equal(
            self._geometry, self.mol.atom_coords()
        ):
            raise ValueError("Rebuild the frozen field after a geometry change")

    def evaluate(self, bulk, *, wca_sites=(), correction_steps=22):
        """Replace the request solvent by bulk, keeping the frozen solute."""
        import solventkernals as sk

        q = self._liquid(bulk)
        return sk.oz_field_two_grid_energy(
            q, self.coarse, self.fine, correction_steps, wca_sites
        )

    def _liquid(self, bulk):
        import solventkernals as sk

        self._check_geometry()
        q = copy(self._request)
        s = q.solvent
        sk.apply_amber_xvv(s, bulk)
        q.solvent = s
        return q

    def insertion(
        self,
        bulk,
        *,
        wca_sites=(),
        correction_steps=22,
        tagged_moment=None,
        tagged_uncharged_cubic_volume=None,
    ):
        """Estimate insertion work for one compact neutral guest, tail included once."""
        plan = FrozenInsertionPlan(
            self,
            bulk,
            wca_sites=wca_sites,
            correction_steps=correction_steps,
            tagged_moment=tagged_moment,
            tagged_uncharged_cubic_volume=tagged_uncharged_cubic_volume,
        )
        return plan.evaluate(self)


class FrozenRISMField(_FrozenGrid, _RISM):
    """One neutral AO density, many pure liquids at a common geometry and mesh.

    Prepare the complete coarse and fine ESP once. The grid centre and solute
    LJ parameters come from coarse. evaluate() returns a scalar KH estimate
    (eV, no tail) and convergence diagnostics; no orbital updates or forces.
    interpolate=True samples the fine potential directly near the atoms and
    interpolates it elsewhere. False samples every cell independently.
    """

    def __init__(
        self, mol, dm, coarse, *, auxbasis="def2-universal-jkfit", interpolate=False
    ):
        from libsolvent import EV_PER_HARTREE
        from pyscf import gto, lib
        from pyscf.data import radii

        super().__init__(mol, coarse)
        q = self._request
        n = q.grid_points
        if (
            mol.charge != 0
            or n < 8
            or not np.isfinite(q.grid_spacing)
            or q.grid_spacing <= 0
        ):
            raise ValueError("Need a neutral solute and periodic coarse grid (n >= 8)")
        packed = lib.pack_tril(2 * self._density(dm))
        packed[np.cumsum(np.arange(1, mol.nao + 1)) - 1] *= 0.5
        aux, coef = _coulomb_projection(mol, auxbasis, packed=packed)
        centre = q.rism_grid_center
        origin = np.array([centre.x, centre.y, centre.z]) / radii.BOHR
        dx = q.grid_spacing / radii.BOHR

        def sample(points, spacing):
            width = np.sqrt(6.0) / spacing
            phi = _nuclear_potential(mol, points, width)
            block = max(1, (16 * 1024**2) // (8 * aux.nao))
            for j in range(0, len(points), block):
                part = points[j : j + block]
                probes = gto.fakemol_for_charges(
                    part, expnt=np.full(len(part), width**2)
                )
                phi[j : j + block] -= coef @ gto.mole.intor_cross(
                    "int2c2e", aux, probes
                )
            return phi * EV_PER_HARTREE

        low = _lattice(n, True)
        high = _lattice(2 * n, True)
        points = origin + high * (dx / 2)
        if not interpolate:
            self.coarse = sample(origin + low * dx, dx)
            self.fine = sample(points, dx / 2)
        else:
            from scipy.spatial import cKDTree

            # Four extra layers cover the six-node stencil even on ghost faces.
            padded = sample(origin + _lattice(n + 8, False) * dx, dx).reshape(
                (n + 8,) * 3
            )

            def gather(cube, indices):
                xyz = (indices + (len(cube) - 1) / 2).astype(np.intp)
                return cube[tuple(xyz.T[::-1])]

            self.coarse = gather(padded, low)
            self.fine = gather(_prolong_esp(padded), high)
            # Three stencil cells plus one guard cell, not a solvent parameter.
            near = cKDTree(self._geometry).query(points, p=np.inf)[0] <= 4 * dx
            self.fine[near] = sample(points[near], dx / 2)
        self.coarse.setflags(write=False)
        self.fine.setflags(write=False)


@lru_cache(maxsize=64)
def _atomic_esp(z, basis, spacing):
    """Neutral spherical RHF potential in eV/e for a cell of width spacing (bohr)."""
    from pyscf import df, gto, scf
    from scipy.interpolate import CubicSpline

    atom = gto.M(atom=[(z, (0, 0, 0))], basis=basis, spin=z % 2, verbose=0)
    dm = scf.hf.init_guess_by_atom(atom)
    if abs(np.sum(dm * atom.intor_symmetric("int1e_ovlp")) - z) > 1e-9:
        raise ValueError("Need all electrons for the isolated atom")
    width = np.sqrt(6.0) / spacing
    # Resolve the Gaussian probe even on unusually fine meshes.
    dr = min(0.005, spacing / 32)
    r = np.linspace(0, 24, int(np.ceil(24 / dr)) + 1)
    points = np.zeros((len(r), 3))
    points[:, 0] = r
    v = _nuclear_potential(atom, points, width)
    for i in range(0, len(r), 256):
        xyz = points[i : i + 256]
        probes = gto.fakemol_for_charges(xyz, expnt=np.full(len(xyz), width**2))
        v[i : i + len(xyz)] -= np.einsum(
            "ij,ijk->k", dm, df.incore.aux_e2(atom, probes)
        )
    from libsolvent import EV_PER_HARTREE

    v *= EV_PER_HARTREE
    if not np.isfinite(v).all() or abs(v[-1]) > 1e-10:
        raise ValueError("Unresolved isolated-atom electrostatic tail")
    return CubicSpline(r, v, bc_type="clamped")


class AtomicRISMField(_FrozenGrid):
    """Point charges plus neutral-atom potentials, with no molecular SCF.

    Pass a neutral Kokkos KH request in angstrom. basis is an all-electron
    PySCF basis name or a dictionary keyed by atomic number. The supplied
    partial charges are not adjusted. Do not combine with a full molecular ESP.
    """

    def __init__(self, coarse, *, basis="6-31g*"):
        from pyscf.data import radii
        from scipy.spatial.distance import cdist

        q = self._request = _RISM._checked_request(coarse)
        atoms = q.molecule.atoms
        charges = np.array([a.charge for a in atoms])
        centre = np.asarray(q.rism_grid_center.as_tuple())
        if (
            not atoms
            or any(a.atomic_number <= 0 for a in atoms)
            or not np.isfinite(charges).all()
            or abs(charges.sum()) > 1e-8
            or not np.isfinite(centre).all()
            or q.grid_points < 8
            or not np.isfinite(q.grid_spacing)
            or q.grid_spacing <= 0
            or not np.isfinite(q.rism_minimum_distance)
            or q.rism_minimum_distance <= 0
        ):
            raise ValueError("Need neutral atomic charges and a valid periodic grid")
        positions = np.array([a.position.as_tuple() for a in atoms])
        # The regularised point-charge core must not reach the open-face stencil.
        padding = (q.grid_points / 2 - 2.5) * q.grid_spacing
        if not np.all(np.abs(positions - centre) < padding - q.rism_minimum_distance):
            raise ValueError("Increase padding around the solute")

        def sample(n, spacing):
            grid = centre + _lattice(n, True) * spacing
            phi = np.zeros(len(grid))
            for a, pos in zip(atoms, positions, strict=True):
                z = a.atomic_number
                name = basis if isinstance(basis, str) else basis[z]
                curve = _atomic_esp(z, name, spacing / radii.BOHR)
                r = cdist(grid, pos[None]).ravel()
                phi += (
                    14.3996454784255 * a.charge / np.maximum(r, q.rism_minimum_distance)
                )
                mask = r < curve.x[-1] * radii.BOHR
                # Uniform knots: evaluate the clamped cubic without a binary
                # search per cell.
                t = r[mask] / radii.BOHR
                j = np.minimum((t / curve.x[1]).astype(np.intp), len(curve.x) - 2)
                t -= curve.x[j]
                c = curve.c
                phi[mask] += ((c[0, j] * t + c[1, j]) * t + c[2, j]) * t + c[3, j]
            phi.setflags(write=False)
            return phi

        self.coarse = sample(q.grid_points, q.grid_spacing)
        self.fine = sample(2 * q.grid_points, q.grid_spacing / 2)


def _packing_key(q):
    # Atomic charges are replaced by the supplied ESP on both grids.
    return (
        q.grid_points,
        q.grid_spacing,
        q.rism_grid_center.as_tuple(),
        q.rism_minimum_distance,
        tuple(
            (a.atomic_number, a.position.as_tuple(), a.rism_lj_sigma, a.rism_lj_epsilon)
            for a in q.molecule.atoms
        ),
    )


class FrozenInsertionPlan:
    """Reuse a single uncharged KH calculation across frozen electronic states.

    The first field defines the solute contacts, grid and numerical controls.
    The plan fixes the solvent, tags and WCA selection. Further fields supply
    only their ESPs; electronic methods and AO bases may differ.
    """

    def __init__(
        self,
        field: _FrozenGrid,
        bulk,
        *,
        wca_sites=(),
        correction_steps=22,
        tagged_moment=None,
        tagged_uncharged_cubic_volume=None,
    ):
        import solventkernals as sk

        if (tagged_moment is None) != (tagged_uncharged_cubic_volume is None):
            raise ValueError("Supply both tagged solvent inputs together")
        self._request = q = field._liquid(bulk)
        self._key = _packing_key(q)
        self._sites = tuple(wca_sites)
        self._steps = correction_steps
        self._coupled = any(site.charge != 0 for site in bulk.sites)
        self._tail = sk.oz_lj_tail(q, wca_sites=self._sites)
        self._zero = sk.oz_field_two_grid_energy(
            q,
            np.zeros_like(field.coarse),
            np.zeros_like(field.fine),
            self._steps,
            self._sites,
        )
        args = (
            bulk,
            self._zero.direct_moment + self._tail.direct_moment,
            self._zero.cubic_volume,
        )
        if tagged_moment is None:
            self._ref = sk.OzInsertionReference(*args)
        else:
            self._ref = sk.OzInsertionReference.tagged(
                *args, tagged_moment, tagged_uncharged_cubic_volume
            )

    def evaluate(self, field: _FrozenGrid):
        """Return insertion in eV including the tail, without repeating packing."""
        import solventkernals as sk

        field._check_geometry()
        if _packing_key(field._request) != self._key:
            raise ValueError(
                "Insertion plan requires the same solute contacts and grid"
            )
        state = self._zero
        if self._coupled:
            state = sk.oz_field_two_grid_energy(
                self._request, field.coarse, field.fine, self._steps, self._sites
            )
        energy = self._ref.evaluate(
            state.energy + self._tail.energy,
            state.direct_moment + self._tail.direct_moment,
        )
        return FrozenInsertion(energy, state, self._zero, self._tail)
