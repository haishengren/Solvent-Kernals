#!/usr/bin/env python3
"""Hold the C-PCM surface operator fixed; test point versus Gaussian solute probes."""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "pcm_comparison", ROOT / "benchmarks/program-comparison/pyscf/run.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

import numpy as np
import pyscf
from pyscf import scf, gto, lib
from pyscf.solvent import pcm
from pyscf.dft.gen_grid import LEBEDEV_ORDER
from threadpoolctl import threadpool_limits


class PointCoupling(ref.CachedCholesky):
    """Same S; sample nuclear and electron potential at tessera centers.

    The transposed point-sampling map supplies the variational AO reaction
    matrix, so the SCF and its energy correspond to the same discretization.
    """
    point_nuclear = True
    point_electron = True

    def build(self, ng=None):
        super().build(ng)
        centers = self.surface["grid_coords"]
        distance = np.linalg.norm(centers[:, None, :] - self.mol.atom_coords()[None, :, :], axis=2)
        vpoint = (1. / distance) @ self.mol.atom_charges()
        self.nuclear_probe_maxdiff = np.max(np.abs(self.v_grids_n - vpoint))
        if self.point_nuclear:
            self.v_grids_n = vpoint
        self.point_pot = self.mol.intor("int1e_grids", grids=centers)

    def _get_v(self, dm):
        if self.point_electron:
            return np.einsum("nij,xij->xn", self.point_pot, dm, optimize=True)
        return super()._get_v(dm)

    def _get_vmat(self, q):
        if self.point_electron:
            return -np.einsum("n,nij->ij", q, self.point_pot, optimize=True)[None, :, :]
        return super()._get_vmat(q)


class ContactCoupling(PointCoupling):
    """First heat-kernel correction to a point-sampled AO Coulomb integral."""
    point_nuclear = False

    def build(self, ng=None):
        super().build(ng)
        ao = self.mol.eval_gto("GTOval_sph", self.surface["grid_coords"])
        w = np.pi / self.surface["charge_exp"]**2
        self.point_pot -= np.einsum("n,ni,nj->nij", w, ao, ao, optimize=True)


class PointNuclei(PointCoupling):
    point_electron = False


class PointElectrons(PointCoupling):
    point_nuclear = False


PROBES = {"gaussian": ref.CachedCholesky, "point": PointCoupling,
          "contact": ContactCoupling, "point_nuclei_only": PointNuclei, "point_electrons_only": PointElectrons}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--probes", nargs="+", choices=list(PROBES), default=list(PROBES))
    p.add_argument("--cases", nargs="+", choices=ref.SYSTEMS, default=list(ref.SYSTEMS))
    p.add_argument("--lebedev-order", type=int, choices=tuple(LEBEDEV_ORDER), default=29)
    p.add_argument("--dielectric", type=float, default=78.3553)
    args = p.parse_args()
    lib.num_threads(1)
    out = dict(pyscf=pyscf.__version__, dielectric=args.dielectric, grid_points_per_atom=LEBEDEV_ORDER[args.lebedev_order],
               units="hartree", rows=[])
    with threadpool_limits(limits=1):
        for system in args.cases:
            atoms, charge = ref.SYSTEMS[system]
            mol = gto.M(atom=atoms, charge=charge, basis="6-31g*", spin=0, cart=False,
                        unit="Angstrom", symmetry=False, verbose=0)
            for label in args.probes:
                sol = ref.configure(PROBES[label](mol))
                sol.eps = args.dielectric
                sol.lebedev_order = args.lebedev_order
                mf = pcm.pcm_for_scf(scf.RHF(mol), sol)
                mf.conv_tol, mf.conv_tol_grad = 1.e-11, 1.e-8
                e = mf.kernel()
                if not mf.converged:
                    raise RuntimeError(f"Unconverged {system} with {label} probes")
                row = dict(system=system, probe=label, total_Eh=float(e),
                           E_sol_Eh=float(sol.e), surface_points=len(sol.v_grids_n))
                if isinstance(sol, PointCoupling):
                    dm = mf.make_rdm1()[None, :, :]
                    vp = np.einsum("nij,xij->xn", sol.point_pot, dm, optimize=True)
                    vg = pcm.PCM._get_v(sol, dm)
                    row.update(max_abs_nuclear_probe_difference_Eh_per_e=float(sol.nuclear_probe_maxdiff),
                               max_abs_electronic_probe_difference_at_this_density_Eh_per_e=float(np.max(np.abs(vp-vg))))
                print(row, flush=True)
                out["rows"].append(row)
                args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
