"""Independent active-space, frozen-energy and 3D-RISM derivative checks."""

import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"
if find_spec("pyscf") is None:
    raise SystemExit(77)

import numpy as np
import solventkernals as sk
from cpu_api import two_site_bulk
from libsolvent import EV_PER_HARTREE
from pyscf import cc, ci, dft, gto, mcscf, mp, scf
from solventkernals.pyscf_embedding import (
    AtomicRISMField,
    FrozenInsertionPlan,
    FrozenRISMField,
    GridRISM,
    LowdinRISM,
    embed,
)
from solventkernals.pyscf_surface import PreparedIEFPCM


def check_pcm(atom_radii_bohr=None):
    mol = gto.M(atom="He 0 0 0; H 0 0 1", charge=1, basis="sto-3g", verbose=0)
    hf = scf.RHF(mol).run(conv_tol=1e-12)
    dm = hf.make_rdm1()
    p = PreparedIEFPCM(mol, atom_radii_bohr=atom_radii_bohr)
    p.lebedev_order = 11
    # Independent two-electron full-space limit, not just a shared AO backend.
    energies = []
    for method in (
        ci.CISD,
        lambda m: cc.CCSD(m).set(conv_tol=1e-11, conv_tol_normt=1e-9),
        lambda m: mcscf.CASCI(m, 2, 2),
        lambda m: mcscf.CASSCF(m, 2, 2),
    ):
        state = embed(hf, p, method)
        assert state.cycles > 1 and state.field_residual <= 1e-8
        faster = embed(hf, p, method, field_diis=True)
        _, checked = p.kernel(faster.density_ao)
        np.testing.assert_allclose(
            faster.energy_hartree, state.energy_hartree, rtol=0, atol=1e-9
        )
        assert np.max(abs(checked - faster.applied_field_ao)) <= 1e-8
        energies.append(state.energy_hartree)
    tracked = embed(hf, p, lambda m: mcscf.CASSCF(m, 2, 2), continue_casscf=True)
    np.testing.assert_allclose(tracked.min_active_overlap, 1.0, rtol=0, atol=1e-12)
    seed = tracked.casscf_seed
    assert not seed.coefficients.flags.writeable
    factory = lambda m: mcscf.CASSCF(m, 2, 2)
    other = PreparedIEFPCM(mol, atom_radii_bohr=atom_radii_bohr)
    other.eps, other.lebedev_order = 4.5, 11
    restarted = embed(hf, other, factory, casscf_seed=seed)
    independent = embed(hf, other, factory)
    assert independent.casscf_seed is None
    np.testing.assert_allclose(
        restarted.energy_hartree, independent.energy_hartree, rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(
        seed.active_overlap(restarted.casscf_seed), 1.0, atol=1e-12, rtol=0
    )
    with np.testing.assert_raises(ValueError):
        embed(hf, other, factory, casscf_seed=seed, frozen=True)
    with np.testing.assert_raises(ValueError):
        embed(hf, other, lambda m: mcscf.CASSCF(m, 1, 2), casscf_seed=seed)
    moved = mol.set_geom_("He 0 0 0; H 0 0 1.1", inplace=False)
    with np.testing.assert_raises(ValueError):
        embed(scf.RHF(moved).run(), PreparedIEFPCM(moved), factory, casscf_seed=seed)
    energies.append(tracked.energy_hartree)
    np.testing.assert_allclose(energies, energies[0], rtol=0, atol=1e-8)
    with np.testing.assert_raises(ValueError):
        embed(hf, p, lambda m: mcscf.CASCI(m, 2, 2), continue_casscf=True)
    for ref in (hf, dft.RKS(mol, xc="PBE0").run(conv_tol=1e-12)):
        explicit = embed(ref, p)
        native = ref.copy().PCM(p).run()
        np.testing.assert_allclose(
            explicit.energy_hartree, native.e_tot, atol=1e-9, rtol=0
        )
        with np.testing.assert_raises(ValueError):
            embed(native, p)
    frozen = embed(hf, p, mp.MP2, frozen=True)
    assert frozen.cycles == 1 and frozen.field_residual is None
    g, v = p.kernel(dm)
    aux = scf.RHF(mol)
    aux.get_hcore = lambda *args: hf.get_hcore() + v
    aux.conv_tol = 1e-12
    aux.kernel(dm0=dm)
    e = mp.MP2(aux).run().e_tot
    np.testing.assert_allclose(
        frozen.energy_hartree, e + g - np.sum(dm * v), atol=1e-9, rtol=0
    )
    np.testing.assert_array_equal(dm, hf.make_rdm1())
    with np.testing.assert_raises(RuntimeError):
        embed(hf, p, mp.MP2, max_cycle=1, field_tol=1e-14)
    with np.testing.assert_raises(ValueError):
        embed(hf, p, lambda m: mp.MP2(hf))


def check_smd():
    from solventkernals.pyscf_surface import PreparedSMD, smd_cds_plan, smd_donor_sector

    mol = gto.M(atom="O 0 0 0; H .75 0 .58; H -.75 0 .58", basis="sto-3g", verbose=0)
    v = sk.solvent_parameters("1,4-dioxane")
    env = PreparedSMD(mol, v.name, spatial_response=False)
    r, u = smd_donor_sector(mol, v, [])
    bare = PreparedIEFPCM(mol, atom_radii_bohr=r, atom_offsets_bohr=u)
    bare.eps = v.dielectric
    bare.lebedev_order = env.lebedev_order = 11
    cds = smd_cds_plan(mol).evaluate(v).energy / EV_PER_HARTREE
    assert abs(cds) > 1e-5
    hf = scf.RHF(mol).run(conv_tol=1e-11)
    for ref in (hf, dft.RKS(mol, xc="PBE0").run(conv_tol=1e-11)):
        native = ref.copy().SMD(env).run()
        assert native.converged
        np.testing.assert_allclose(native.scf_summary["e_cds"], cds, rtol=0, atol=1e-12)
        expected = ref.copy().PCM(bare).run().e_tot + cds
        np.testing.assert_allclose(native.e_tot, expected, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            embed(ref, env).energy_hartree, expected, rtol=0, atol=1e-9
        )
    for method in (
        mp.MP2,
        cc.CCSD,
        ci.CISD,
        lambda m: mcscf.CASCI(m, 2, 2),
        lambda m: mcscf.CASSCF(m, 2, 2),
    ):
        for frozen in (True, False):
            a, b = [embed(hf, p, method, frozen=frozen) for p in (bare, env)]
            np.testing.assert_allclose(
                b.energy_hartree - a.energy_hartree, cds, rtol=0, atol=1e-9
            )
            np.testing.assert_allclose(a.density_ao, b.density_ao, rtol=0, atol=1e-9)
    # Rebuild the CDS cache and directional surface together after a geometry change.
    acid = gto.M(
        atom="C 0 0 0; O 1.22 0 0; O -.70 1.12 0; H -.20 1.95 0; H -.55 -.94 0",
        basis="sto-3g",
        verbose=0,
    )
    env = PreparedSMD(acid, v.name, oh_bonds=[(2, 3)])
    before = env.get_cds()
    shift = env.atom_offsets_bohr.copy()
    x = acid.atom_coords()
    x[3, 0] += 0.2
    moved = acid.set_geom_(x, unit="Bohr", inplace=False)
    env.reset(moved)
    assert abs(env.get_cds() - before) > 1e-8 and not np.allclose(
        shift, env.atom_offsets_bohr
    )
    np.testing.assert_allclose(
        env.get_cds(), smd_cds_plan(moved).evaluate(v).energy / EV_PER_HARTREE
    )


def check_prolongation():
    from solventkernals.pyscf_embedding import _prolong_esp

    def polynomial(axis):
        z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
        return 3 * x**5 - x * y * z**3 + 2 * y**4 - z**2

    for n in (9, 12):
        coarse = polynomial(np.arange(n + 8) - (n + 7) / 2)
        fine = polynomial((np.arange(2 * n + 6) - (2 * n + 5) / 2) / 2)
        np.testing.assert_allclose(_prolong_esp(coarse), fine, atol=1e-10, rtol=0)


def check_rism():
    m = gto.M(atom="H 0 0 0; F 0 0 .92", basis="sto-3g", verbose=0)
    hf = scf.RHF(m).run()
    s = sk.SolventParameters()
    sites = []
    for name, charge in [("A", 0.005), ("B", -0.005)]:
        a = sk.RismSite(name)
        a.bulk_density = 0.01
        a.charge = charge
        sites.append(a)
    s.rism_sites = sites
    chi = sk.RismRadialSusceptibility()
    chi.sample_count = 20
    chi.wave_number_spacing = 1.0
    chi.values = [1.0] * 20 + [0.0] * 40 + [1.0] * 20
    s.rism_radial_susceptibility = chi
    atoms = sk.Molecule(
        [
            sk.Atom(1, 0.0, 1.0, sk.Vec3(0.0, 0.0, 0.0)),
            sk.Atom(9, 0.0, 1.0, sk.Vec3(0.0, 0.0, 0.92)),
        ]
    )
    q = sk.SolvationRequest(atoms, s, sk.ModelKind.RISM3D, sk.DerivativeLevel.Energy)
    q.grid_points = 12
    q.grid_spacing = 1.0
    q.rism_minimum_distance = 0.8
    q.parallel.backend = sk.ParallelBackend.Kokkos
    q.convergence_threshold = 1e-11
    p = LowdinRISM(m, q)
    d = hf.make_rdm1()
    _, v = p.kernel(d)
    x = np.outer(hf.mo_coeff[:, 0], hf.mo_coeff[:, -1])
    x = x + x.T
    h = 1.0e-4
    fd = (p.kernel(d + h * x)[0] - p.kernel(d - h * x)[0]) / (2 * h)
    assert abs(fd) > 1.0e-8
    np.testing.assert_allclose(fd, np.sum(x * v), atol=1e-9, rtol=1e-5)
    ans = embed(hf, p, mp.MP2)
    assert ans.field_residual <= 1e-8
    assert not q.reaction_potential_points and all(
        a.charge == 0 for a in q.molecule.atoms
    )
    with np.testing.assert_raises(ValueError):
        p.kernel(d * 0.5)
    for periodic in (False, True):
        for auxiliary in (None, "def2-universal-jkfit"):
            grid = GridRISM(m, q, periodic=periodic, auxbasis=auxiliary)
            e, v = grid.kernel(d)
            streamed = GridRISM(
                m,
                q,
                periodic=periodic,
                ao_cache_mib=0,
                auxbasis=auxiliary,
                warm_start=False,
            )
            e2, v2 = streamed.kernel(d)
            assert np.isfinite(grid.cubic_volume)
            np.testing.assert_allclose(
                grid.cubic_volume, streamed.cubic_volume, atol=1e-12
            )
            np.testing.assert_allclose(e, e2, rtol=0, atol=1e-12)
            np.testing.assert_allclose(v, v2, rtol=0, atol=1e-11)
            if periodic:
                fields = grid.pair_fields(d)
                np.testing.assert_allclose(
                    fields.energy / EV_PER_HARTREE, e, atol=1e-12, rtol=0
                )
                assert len(fields.rism_direct_correlation) == 2 * q.grid_points**3
            else:
                with np.testing.assert_raises(ValueError):
                    grid.pair_fields(d)
            assert grid.cache_bytes > streamed.cache_bytes
            fd = (grid.kernel(d + h * x)[0] - grid.kernel(d - h * x)[0]) / (2 * h)
            assert abs(fd) > 1e-9
            np.testing.assert_allclose(fd, np.sum(x * v), atol=1e-9, rtol=1e-5)
            if auxiliary:
                # Independent Fourier moments check actual fitted density,
                # including the translation of p and off-centre s shells.
                from pyscf import lib
                from pyscf.gto import ft_ao

                coeff = lib.pack_tril(2 * d)
                coeff[grid._diagonal] *= 0.5
                vectors = np.vstack([np.zeros(3), np.eye(3) * 1e-5])
                transform = ft_ao.ft_ao(grid._aux, vectors) @ (grid._projection @ coeff)
                np.testing.assert_allclose(transform[0], m.nelectron, atol=1e-9, rtol=0)
                target = np.einsum("xij,ji->x", m.intor("int1e_r"), d)
                np.testing.assert_allclose(
                    -transform[1:].imag / 1e-5, target, atol=1e-7, rtol=0
                )
    with np.testing.assert_raises(ValueError):
        GridRISM(m, q, ao_cache_mib=-1)
    with np.testing.assert_raises(ValueError):
        GridRISM(m, q, wca_sites=[2])
    atoms = q.molecule.atoms
    atoms[1].rism_lj_sigma, atoms[1].rism_lj_epsilon = 2.1, 0.006
    q.molecule = sk.Molecule(atoms)
    sites[1].lj_sigma, sites[1].lj_epsilon = 1.4, 0.003
    s.rism_sites = sites
    q.solvent = s
    grid = GridRISM(m, q, periodic=True, wca_sites=[1])
    e, v = grid.kernel(d)
    assert e > GridRISM(m, q, periodic=True).kernel(d)[0] + 1e-6
    fd = (grid.kernel(d + h * x)[0] - grid.kernel(d - h * x)[0]) / (2 * h)
    np.testing.assert_allclose(fd, np.sum(x * v), atol=1e-9, rtol=1e-5)
    with TemporaryDirectory() as tmp:
        inert = two_site_bulk(Path(tmp) / "zero.xvv", 0.0, 0.0, 0.0, first_site=0.0)
    sk.apply_amber_xvv(s, inert)
    q.solvent = s
    neutral = GridRISM(m, q, periodic=True)
    assert neutral.cache_bytes == 0
    # The public ESP remains available; compare with an actual ESP-driven solve.
    phi = neutral.potential(d) * EV_PER_HARTREE
    assert np.max(abs(phi)) > 0
    reference = sk.oz_kh_field(q, phi, periodic=True)
    with patch.object(sk, "oz_kh_field", wraps=sk.oz_kh_field) as solve:
        for dm in (d, d + h * x):
            energy, field = neutral.kernel(dm)
            assert energy == reference.energy / EV_PER_HARTREE
            np.testing.assert_array_equal(field, np.zeros_like(d))
            neutral.insertion_correction(inert)
        e, v = neutral.insertion_response(inert).kernel(d)
        np.testing.assert_allclose(
            e, energy + neutral.insertion_correction(inert), atol=1e-13, rtol=0
        )
        np.testing.assert_array_equal(v, np.zeros_like(d))
        assert neutral.adjoint_iterations == 0
        assert solve.call_count == 1
        neutral.wca_sites = (1,)
        assert neutral.kernel(d)[0] > energy
        neutral.insertion_correction(inert)
        assert solve.call_count == 2
        with np.testing.assert_raises(ValueError):
            neutral.kernel(d * 0.5)
        with np.testing.assert_raises(RuntimeError):
            neutral.insertion_correction(inert)
        cold = GridRISM(m, q, warm_start=False)
        cold.kernel(d)
        cold.kernel(d)
        assert solve.call_count == 4
    with TemporaryDirectory() as tmp:
        bulk = two_site_bulk(Path(tmp) / "pair.xvv", 0.0, 0.0, 1.0)
    sk.apply_amber_xvv(s, bulk)
    q.solvent = s
    q.rism_mixing = 1.0
    q.rism_iteration.stationary_energy = True
    grid = GridRISM(m, q, periodic=True, wca_sites=[1])
    with np.testing.assert_raises(RuntimeError):
        grid.insertion_correction(bulk)
    with np.testing.assert_raises(ValueError):
        GridRISM(m, q).insertion_correction(bulk)
    with patch.object(sk, "oz_kh_field", wraps=sk.oz_kh_field) as solve:
        for i, density in enumerate((d, d + h * x)):
            grid.kernel(density)
            moment = grid.direct_moment
            previous = grid._previous
            offset = grid.insertion_correction(bulk)
            assert grid._previous is previous and grid.direct_moment == moment
            assert grid.insertion_correction(bulk) == offset
            assert solve.call_count == i + 2  # only one uncharged solve
        grid.wca_sites = ()
        with np.testing.assert_raises(RuntimeError):
            grid.insertion_correction(bulk)
        grid.kernel(d)
        offset = grid.insertion_correction(bulk)
        with np.testing.assert_raises(ValueError):
            grid.insertion_correction(bulk, tagged_moment=-24.0)
        adjusted = grid.insertion_correction(
            bulk, tagged_moment=-24.0, tagged_uncharged_cubic_volume=1.0
        )
        assert solve.call_count == 5
    # Check both tail contributions with a separate zero-charge solve.
    off = sk.oz_periodic_kh(q)
    assert off.converged
    tail = sk.oz_lj_tail(q)
    moment = 0.03 * np.sum(off.rism_direct_correlation) * q.grid_spacing**3
    ref = sk.OzInsertionReference(
        bulk, moment + tail.direct_moment, sk.oz_cubic_volume(bulk, off, q.grid_spacing)
    )
    np.testing.assert_allclose(
        offset * EV_PER_HARTREE,
        ref.evaluate(tail.energy, grid.direct_moment + tail.direct_moment),
        rtol=0,
        atol=1e-10,
    )
    normalized = sk.OzInsertionReference.tagged(
        bulk,
        moment + tail.direct_moment,
        sk.oz_cubic_volume(bulk, off, q.grid_spacing),
        -24.0,
        1.0,
    )
    np.testing.assert_allclose(
        adjusted * EV_PER_HARTREE,
        normalized.evaluate(tail.energy, grid.direct_moment + tail.direct_moment),
        rtol=0,
        atol=1e-10,
    )
    with np.testing.assert_raises(ValueError):
        grid.kernel(d * 0.5)
    with np.testing.assert_raises(RuntimeError):
        grid.insertion_correction(bulk)
    raw, raw_field = grid.kernel(d)
    for tags in ({}, {"tagged_moment": -24.0, "tagged_uncharged_cubic_volume": 1.0}):
        response = grid.insertion_response(bulk, **tags)
        energy, field = response.kernel(d)
        np.testing.assert_allclose(
            energy, raw + grid.insertion_correction(bulk, **tags), atol=1e-11, rtol=0
        )
        assert grid.adjoint_residual <= q.convergence_threshold
        assert np.max(abs(field - raw_field)) > 1e-7
        fd = (response.kernel(d + h * x)[0] - response.kernel(d - h * x)[0]) / (2 * h)
        np.testing.assert_allclose(fd, np.sum(field * x), atol=1e-8, rtol=1e-5)
    # At fixed contacts packing changes the scalar work but not the AO derivative.
    pack_tags = {"tagged_moment": -24.0, "tagged_entropy_volume": 1.0}
    # Public scalar preset: matched FP64 control, no change to the caller.
    assert q.rism_iteration.acceleration == sk.RismAcceleration.Auto
    before = q.rism_iteration.coefficient_limit
    mixed = sk.oz_solvation_energy(q, bulk, wca_sites=[1], **pack_tags)
    full = sk.oz_packing_cycle(q, [1], fp32_history=False).evaluate(bulk, **pack_tags)
    np.testing.assert_allclose(mixed, full, atol=1e-10, rtol=0)
    assert q.rism_iteration.coefficient_limit == before
    assert q.rism_iteration.acceleration == sk.RismAcceleration.Auto
    with patch.object(sk, "oz_packing_cycle", wraps=sk.oz_packing_cycle) as packing:
        packed = grid.insertion_response(bulk, **pack_tags)
        e_pack, v_pack = packed.kernel(d)
        np.testing.assert_allclose(v_pack, field, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            e_pack, raw + grid.insertion_correction(bulk, **pack_tags), atol=1e-11, rtol=0
        )
        fd = (packed.kernel(d + h * x)[0] - packed.kernel(d - h * x)[0]) / (2 * h)
        np.testing.assert_allclose(fd, np.sum(v_pack * x), atol=1e-8, rtol=1e-5)
        assert packing.call_count == 1
        grid.wca_sites = (1,)
        packed.kernel(d)
        assert packing.call_count == 2
    with np.testing.assert_raises(ValueError):
        grid.insertion_correction(bulk, **pack_tags, tagged_uncharged_cubic_volume=1.0)
    with np.testing.assert_raises(ValueError):
        grid.insertion_correction(bulk, tagged_entropy_volume=1.0)
    with np.testing.assert_raises(ValueError):
        GridRISM(m, q, closure="invalid")
    second = GridRISM(m, q, periodic=True, wca_sites=[1], closure="pse2")
    with np.testing.assert_raises(ValueError):
        second.pair_fields(d)
    with np.testing.assert_raises(ValueError):
        second.fragment_insertion(bulk, d, [0, 0])
    with patch.object(sk, "oz_pse2_field", wraps=sk.oz_pse2_field) as solve:
        raw2 = second.kernel(d)[0]
        post = raw2 + second.insertion_correction(bulk)
        assert solve.call_count == 2
    with np.testing.assert_raises(ValueError):
        second.insertion_correction(bulk, **pack_tags)
    response = second.insertion_response(bulk)
    energy, field = response.kernel(d)
    np.testing.assert_allclose(energy, post, atol=1e-11, rtol=0)
    assert second.adjoint_residual <= q.convergence_threshold
    fd = (response.kernel(d + h * x)[0] - response.kernel(d - h * x)[0]) / (2 * h)
    np.testing.assert_allclose(fd, np.sum(field * x), atol=1e-8, rtol=1e-5)
    # A single density fit must agree with independently projected AO products.
    from copy import copy

    q.rism_grid_center = sk.Vec3(0.21, -0.32, 0.13)
    fit = "def2-universal-jkfit"
    frozen = FrozenRISMField(m, d, q)
    fast = FrozenRISMField(m, d, q, interpolate=True)
    fine = copy(q)
    fine.grid_points *= 2
    fine.grid_spacing /= 2
    for req, phi in [(q, frozen.coarse), (fine, frozen.fine)]:
        expected = GridRISM(m, req, periodic=True, auxbasis=fit).potential(d)
        np.testing.assert_allclose(phi, expected * EV_PER_HARTREE, atol=1e-10, rtol=0)
        assert not phi.flags.writeable
    np.testing.assert_allclose(frozen.coarse, fast.coarse, atol=1e-10, rtol=0)
    assert np.max(abs(fast.fine - frozen.fine)) < 0.01
    tags = {"tagged_moment": -24.0, "tagged_uncharged_cubic_volume": 1.0}
    # Independent three-centre AO integrals include both nuclei and the
    # occupancy-averaged atomic density. Only point charges use the LJ floor.
    from pyscf.data import radii

    charged = copy(q)
    atoms = charged.molecule.atoms
    atoms[0].charge = 0.1
    charged.molecule = sk.Molecule(atoms)
    with np.testing.assert_raises(ValueError):
        AtomicRISMField(charged)
    atoms[1].charge = -0.1
    charged.molecule = sk.Molecule(atoms)
    atomic = AtomicRISMField(charged, basis={1: "sto-3g", 9: "sto-3g"})
    sad = scf.hf.init_guess_by_atom(m)
    for req, phi in [(q, atomic.coarse), (fine, atomic.fine)]:
        exact = GridRISM(m, req, periodic=True)
        expected = exact.potential(sad) * EV_PER_HARTREE
        for a in atoms:
            r = np.linalg.norm(
                exact._points * radii.BOHR - a.position.as_tuple(), axis=1
            )
            expected += (
                14.3996454784255 * a.charge / np.maximum(r, req.rism_minimum_distance)
            )
        np.testing.assert_allclose(phi, expected, atol=1e-6, rtol=0)
        assert not phi.flags.writeable
    plan = FrozenInsertionPlan(frozen, bulk, wca_sites=[1], **tags)
    assert (
        plan.evaluate(atomic).energy
        == atomic.insertion(bulk, wca_sites=[1], **tags).energy
    )
    result = frozen.insertion(bulk, wca_sites=[1], **tags)
    state = frozen.evaluate(bulk, wca_sites=[1])
    np.testing.assert_allclose(result.charged.energy, state.energy, atol=1e-11, rtol=0)
    target = GridRISM(m, fine, periodic=True, auxbasis=fit, wca_sites=[1])
    e = target.kernel(d)[0] + target.insertion_correction(bulk, **tags)
    np.testing.assert_allclose(result.energy, e * EV_PER_HARTREE, atol=1e-8, rtol=0)
    other = FrozenRISMField(m, d + h * x, q)
    independent = other.insertion(bulk, wca_sites=[1], **tags)
    with patch.object(
        sk, "oz_field_two_grid_energy", wraps=sk.oz_field_two_grid_energy
    ) as solve:
        plan = FrozenInsertionPlan(frozen, bulk, wca_sites=[1], **tags)
        first = plan.evaluate(frozen)
        second = plan.evaluate(other)
        assert solve.call_count == 3
        assert first.uncharged is second.uncharged
        assert first.energy == result.energy
        assert second.energy == independent.energy
        assert first.energy != second.energy
        shifted = copy(q)
        shifted.rism_grid_center = sk.Vec3(0.0, 0.0, 0.0)
        with np.testing.assert_raises(ValueError):
            plan.evaluate(FrozenRISMField(m, d, shifted))
        changed = copy(q)
        atoms = changed.molecule.atoms
        atoms[1].rism_lj_sigma += 0.1
        changed.molecule = sk.Molecule(atoms)
        with np.testing.assert_raises(ValueError):
            plan.evaluate(FrozenRISMField(m, d, changed))
        assert solve.call_count == 3
        plan = FrozenInsertionPlan(frozen, inert)
        nonpolar = plan.evaluate(frozen)
        assert plan.evaluate(other).energy == nonpolar.energy
        assert solve.call_count == 4 and nonpolar.charged is nonpolar.uncharged
    with np.testing.assert_raises(ValueError):
        frozen.insertion(bulk, tagged_moment=-24.0)
    with np.testing.assert_raises(ValueError):
        FrozenRISMField(m, d * 0.5, q)
    with np.testing.assert_raises(ValueError):
        sk.oz_field_two_grid_energy(q, frozen.coarse, frozen.fine[:, None], 4)
    q.rism_apply_xvv_k0_correction = True
    with np.testing.assert_raises(ValueError):
        LowdinRISM(m, q)


if __name__ == "__main__":
    check_prolongation()
    check_smd()
    check_pcm()
    check_pcm(atom_radii_bohr=[2.8, 2.1])
    sk.initialize_parallel()
    try:
        check_rism()
    finally:
        sk.finalize_parallel()
