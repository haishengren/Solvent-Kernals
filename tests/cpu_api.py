"""Run against a built or installed extension; no external Python dependencies."""
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import libsolvent as legacy
import solventkernals as sk


def two_site_bulk(path, screening, charge, site, *, first_site=-1.):
    # Two sites of one species with identity response at two k points.
    lines = ["%VERSION  VERSION_STAMP = V0001.001"]
    for name, values in [("POINTERS", (2, 2, 1)), ("MTV", (1, 1)), ("NVSP", (2,))]:
        lines.extend(["%FLAG " + name, "%FORMAT(10I8)", "".join(f"{v:8d}" for v in values)])
    lines.extend(["%FLAG ATOM_NAME", "%FORMAT(20A4)", "A   B   "])
    for name, values in [
        ("THERMO", (298., 2., screening, 2., .025, 1.)),
        ("QSPV", (charge, charge)), ("RHOV", (.03, .03)), ("QV", (first_site, site)),
        ("EPSV", (1., 1.)), ("RMIN2V", (1., 1.)),
        ("XVV", (1., 1., 0., 0., 0., 0., 1., 1.))
    ]:
        lines.extend(["%FLAG " + name, "%FORMAT(1P5E24.16)"])
        for i in range(0, len(values), 5):
            lines.append("".join(f"{x:24.16E}" for x in values[i:i+5]))
    path.write_text("\n".join(lines) + "\n")
    return sk.load_amber_xvv(str(path))

class CpuApi(unittest.TestCase):
    def test_conformer_ensemble(self):
        # One twofold state is equivalent to two explicit mirror images.
        g = sk.ConformerEnsemble([-1024., -1023.96875], degeneracies=[1, 2])
        r = g.evaluate([-0.2, -0.31])
        explicit = sk.ConformerEnsemble([0., .03125, .03125])
        alt = explicit.evaluate([-.2, -.31, -.31])
        self.assertAlmostEqual(alt.energy, r.energy)
        self.assertAlmostEqual(2*alt.populations[1], r.populations[1])
        self.assertAlmostEqual(sum(g.gas_populations), 1.)
        self.assertAlmostEqual(sum(r.populations), 1.)
        self.assertEqual(g.evaluate([.7, .7]).energy, .7)
        self.assertEqual(g.evaluate([0., 0.]).populations, g.gas_populations)
        # dG/d(delta_i) is the solution population, not the gas population.
        h = 1.e-6
        fd = (g.evaluate([-.2, -.31+h]).energy-g.evaluate([-.2, -.31-h]).energy)/(2*h)
        self.assertAlmostEqual(fd, r.populations[1], places=8)
        rare = sk.ConformerEnsemble([0., 50.])
        self.assertEqual(rare.gas_populations[1], 0.)
        swapped = rare.evaluate([0., -51.])
        self.assertAlmostEqual(swapped.energy, -1.)
        self.assertAlmostEqual(swapped.populations[1], 1.)
        for invalid in ([], [math.nan], [math.inf]):
            with self.assertRaises(ValueError):
                sk.ConformerEnsemble(invalid)
        for invalid in ([0.], [1., math.nan], [1., 2., 3.]):
            with self.assertRaises(ValueError):
                g.evaluate(invalid)
        with self.assertRaises(ValueError):
            sk.ConformerEnsemble([1.], temperature_kelvin=0.)
        with self.assertRaises(ValueError):
            sk.ConformerEnsemble([1.], degeneracies=[0])
        with self.assertRaises(TypeError):
            sk.ConformerEnsemble([1.], degeneracies=[1.5])

    def test_cds_two_carbons_on_one_nitrogen(self):
        # Synthetic N with two C-H branches. External PySCF MNSol CDSSET
        # totals in kcal/mol. A separate power per C branch fails both.
        xyz = [(7, 0., 0., 0.), (6, 1.46, 0., 0.), (6, -.54, 1.37, 0.),
               (1, 2.01, .95, .05), (1, -1.61, 1.33, .08)]
        bonds = [sk.Bond(0, 1), sk.Bond(0, 2), sk.Bond(1, 3), sk.Bond(2, 4)]

        def molecule(site=None, delta=0.):
            return sk.Molecule([sk.Atom(z, 0., 1.5, sk.Vec3(x + (delta if i == site else 0.), y, t))
                                for i, (z, x, y, t) in enumerate(xyz)], bonds)

        for name, expected in [('water', 7.126231383), ('ethanol', 5.372886814)]:
            solvent = sk.solvent_parameters(name)
            req = sk.SolvationRequest(molecule(), solvent, sk.ModelKind.SMD,
                                      sk.DerivativeLevel.Gradient)
            req.continuum_solver = sk.ContinuumSolver.SurfaceChargeApproximation
            result = sk.evaluate_cpu(req)
            self.assertAlmostEqual(result.energy * 23.060547830619, expected, delta=2e-6)
            self.assertAlmostEqual(sk.SmdCdsPlan(molecule()).evaluate(solvent).energy,
                                   result.energy, places=12)
            step = 1.e-5
            for i in range(len(xyz)):
                ep, em = [sk.SmdCdsPlan(molecule(i, h)).evaluate(solvent).energy
                          for h in (step, -step)]
                self.assertAlmostEqual(result.gradient[i].as_tuple()[0],
                                       (ep-em)/(2*step), delta=1.e-7)

    def test_cds_local_contacts(self):
        # Generic C-O coordination in N-C-O remains active past the
        # special O-C cutoff. The remote C-I contact probes the search span.
        atoms = [sk.Atom(z, 0., 1.5, sk.Vec3(x, 0., 0.)) for z, x in
                 [(7, 0.), (6, 1.4), (8, 2.94), (6, -1.4), (53, -4.02)]]
        edges = [(1, 2), (3, 0), (0, 1), (4, 3)]
        def plan(pairs):
            return sk.SmdCdsPlan(sk.Molecule(atoms, [sk.Bond(i, j) for i, j in pairs]))

        auto = plan([])
        explicit = plan(edges)
        repeated = plan(edges + [(2, 1), (4, 3)])
        isolated = plan(edges[:-1])
        self.assertEqual(len(auto.atom_areas), len(atoms))
        self.assertAlmostEqual(sum(auto.atom_areas), auto.area, places=11)
        self.assertEqual(explicit.atom_areas, auto.atom_areas)
        for name in ('water', 'methanol', 'acetonitrile'):
            v = sk.solvent_parameters(name)
            e = auto.evaluate(v).energy
            self.assertAlmostEqual(explicit.evaluate(v).energy, e, places=13)
            self.assertAlmostEqual(repeated.evaluate(v).energy, e, places=13)
            self.assertNotAlmostEqual(isolated.evaluate(v).energy, e, places=9)
            req = sk.SolvationRequest(sk.Molecule(atoms), v, sk.ModelKind.SMD,
                                       sk.DerivativeLevel.Energy)
            req.continuum_solver = sk.ContinuumSolver.SurfaceChargeApproximation
            self.assertAlmostEqual(e, sk.evaluate_cpu(req).energy, places=12)

    def test_cds_plan(self):
        xyz = [(7, 0., 0.), (6, 1.16, 0.), (6, 2.60, 0.),
               (8, 3.24, 1.19), (1, 4.20, 1.19)]
        atoms = [sk.Atom(z, 0., 1.5, sk.Vec3(x, y, 0.)) for z, x, y in xyz]
        mol = sk.Molecule(atoms, [sk.Bond(0, 1, 3), sk.Bond(1, 2),
                                  sk.Bond(2, 3), sk.Bond(3, 4)])
        plan = sk.SmdCdsPlan(mol)
        self.assertGreater(plan.area, 0.)
        carbon = sk.Molecule([atoms[1]])
        sphere = sk.SmdCdsPlan(carbon)
        self.assertAlmostEqual(sphere.area, 4*math.pi*2.1**2, places=12)
        self.assertAlmostEqual(sphere.contact_area, 4*math.pi*1.7**2, places=12)
        bare = sk.SmdCdsPlan(mol, probe_radius=0.)
        self.assertAlmostEqual(bare.area, bare.contact_area, places=12)
        self.assertLess(plan.contact_area, bare.area)
        for name in ('water', 'methanol', 'n-hexane', 'dimethylformamide',
                     '1,4-dioxane', 'carbon tetrachloride', 'chlorobenzene'):
            solvent = sk.solvent_parameters(name)
            req = sk.SolvationRequest(mol, solvent, sk.ModelKind.SMD, sk.DerivativeLevel.Energy)
            req.continuum_solver = sk.ContinuumSolver.SurfaceChargeApproximation
            terms = plan.evaluate(solvent)
            self.assertAlmostEqual(terms.energy, sk.evaluate_cpu(req).energy, places=12)
            self.assertAlmostEqual(terms.energy, terms.aqueous + terms.refractive +
                                   terms.acidity + terms.basicity + terms.surface_tension +
                                   terms.aromaticity + terms.halogenicity, places=14)
            if name == 'water':
                solvent.name = ' H2O '
                self.assertEqual(terms.energy, plan.evaluate(solvent).aqueous)
            else:
                self.assertEqual(terms.aqueous, 0.)
        mol.atoms = []
        self.assertEqual(plan.evaluate(solvent).energy, terms.energy)
        with self.assertRaises(ValueError):
            sk.SmdCdsPlan(mol)
        for field, value in [('smd_probe_radius', .6), ('smd_parameterized', False),
                             ('smd_hbond_basicity', -1.), ('smd_aromaticity', 2.),
                             ('smd_refractive_index', math.nan)]:
            bad = sk.solvent_parameters('water')
            setattr(bad, field, value)
            with self.assertRaises(ValueError):
                plan.evaluate(bad)
        self.assertFalse(sk.parallel_capabilities().kokkos_initialized)

    def test_neutral_xvv_roundoff(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bulk.xvv"
            bulk = two_site_bulk(path, 1e-16, 2e-15, 1.)
            self.assertEqual(bulk.inverse_debye_length, 0.)
            self.assertEqual(bulk.species_charges, [0., 0.])
            self.assertEqual(sk.oz_collective_insertion(bulk, 0., 0., 0.), 0.)
            ref = sk.OzInsertionReference(bulk, -11., 17.)
            tag = sk.OzInsertionReference.tagged(bulk, -11., 17., -24., 7.)
            self.assertAlmostEqual(tag.site_work, ref.site_work * (7. + 10. / 1.5) / 17.)
            for m, v in [(1., 7.), (2., 7.), (math.nan, 7.), (-24., 0.), (-24., math.inf)]:
                with self.assertRaises(ValueError):
                    sk.OzInsertionReference.tagged(bulk, -11., 17., m, v)
            off = sk.oz_pressure(bulk, .4, -11.)
            on = sk.oz_pressure(bulk, -.2, -9.)
            self.assertAlmostEqual(ref.evaluate(-.2, -9.), .4 - ref.site_work -
                                   ref.molecular_work + on.insertion_pcplus - off.insertion_pcplus)
            with self.assertRaises(ValueError):
                sk.OzInsertionReference(bulk, 0., math.nan)
            with self.assertRaises(ValueError):
                ref.evaluate(math.inf, 0.)
            with self.assertRaises(ValueError):
                ref.evaluate(0., math.nan)
            for case in [(1e-6, 0., 1.), (1e-16, 1., 1.), (1e-16, 0., 1.1)]:
                bad = two_site_bulk(path, *case)
                self.assertGreater(bad.inverse_debye_length, 0.)
                with self.assertRaises(ValueError):
                    sk.oz_pressure(bad, 0., 0.)
                with self.assertRaises(ValueError):
                    sk.OzInsertionReference(bad, 0., 0.)

    def test_standalone_and_host(self):
        xyz, q = [[0.0, 0.0, 0.0]], [1.0]
        self.assertFalse(sk.parallel_capabilities().kokkos_initialized)
        request = sk.make_request(xyz, q, radii=[1.5], derivatives="gradient")
        default = sk.solvate_cpu(xyz, q)
        self.assertTrue(default.converged and math.isfinite(default.energy))
        serial = legacy.solvate(xyz, q, parallel="serial")
        self.assertEqual(default.energy, serial.energy)
        on_request = sk.evaluate_cpu(request)
        self.assertEqual(len(on_request.gradient), 1)
        self.assertEqual(on_request.energy, default.energy)
        self.assertEqual(request.parallel.backend, sk.ParallelBackend.Auto)
        with self.assertRaises(ValueError):
            sk.solvate_cpu(xyz, q, parallel="kokkos")
        with self.assertRaises(RuntimeError):  # Existing Kokkos entry point stays explicit.
            sk.solvate(xyz, q)
        self.assertFalse(sk.parallel_capabilities().kokkos_initialized)
        sk.initialize_parallel()
        try:
            self.assertEqual(sk.evaluate_cpu(request).energy, default.energy)
            self.assertTrue(sk.parallel_capabilities().kokkos_initialized)
        finally:
            sk.finalize_parallel()


if __name__ == "__main__":
    unittest.main()
