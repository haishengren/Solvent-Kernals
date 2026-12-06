#!/usr/bin/env python3
"""Exercise the PySCF PCM replacement object and its SCF attachment path.

The zero-density case is compared with PySCF's PCM energy and analytical
nuclear gradient.  A second H2 calculation attaches the replacement to an
RHF object and checks that the SCF energy, AO solvent matrix, and total nuclear
gradient are finite.  The latter is an integration smoke test; the detailed
cross-code derivative comparison is intentionally kept in
``pyscf_pybind_crosscheck.py`` where the electronic density is disabled.
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", default=os.path.join(root, "build", "SolventKernals", "cpu", "libsolvent", "python"))
    args = parser.parse_args()
    module_dir = os.path.abspath(args.module_dir)
    sys.path.insert(0, os.path.dirname(module_dir) if os.path.basename(module_dir) == "libsolvent" else module_dir)

    import numpy as np
    import libsolvent
    from pyscf import gto, solvent
    from pyscf.solvent.pcm import PCM as pyscf_pcm

    mol = gto.M(
        atom=[("H", (0.0, 0.0, 0.0)), ("He", (3.0, 0.0, 0.0))],
        basis="sto-3g", unit="Angstrom", charge=3, spin=0, verbose=0,
    )
    dm0 = np.zeros((mol.nao_nr(), mol.nao_nr()))
    replacement = libsolvent.PCM(mol)
    e_lib, v_lib = replacement.kernel(dm0)
    g_lib = np.asarray(replacement.grad(dm0))

    reference = pyscf_pcm(mol)
    reference.method = "IEF-PCM"
    reference.eps = 78.3553
    reference.vdw_scale = 1.0
    reference.r_probe = 1.4
    reference.lebedev_order = 29
    reference.surface_discretization_method = "SWIG"
    e_ref, _ = reference.kernel(dm0)
    g_ref = np.asarray(reference.grad(dm0))
    energy_error = abs(float(e_lib - e_ref))
    gradient_error = float(np.max(np.abs(g_lib - g_ref)))
    if energy_error > 1e-8 or gradient_error > 1e-8:
        raise SystemExit(
            f"zero-density replacement mismatch: energy={energy_error:.6e} Ha, "
            f"gradient={gradient_error:.6e} Ha/Bohr"
        )

    mol_h2 = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g",
                   unit="Angstrom", verbose=0)
    previous = libsolvent.patch_pyscf_pcm()
    try:
        mf = solvent.PCM(mol_h2.HF())
        total_energy = float(mf.kernel())
        total_gradient = np.asarray(mf.nuc_grad_method().kernel())
        solvent_energy = float(mf.with_solvent.e)
        solvent_matrix = np.asarray(mf.with_solvent.v)
    finally:
        solvent.pcm.PCM, solvent.pcm.pcm_for_scf = previous

    values = [total_energy, solvent_energy, *total_gradient.ravel(), *solvent_matrix.ravel()]
    if not np.all(np.isfinite(values)):
        raise SystemExit("SCF replacement produced a non-finite energy, gradient, or AO matrix")
    if solvent_matrix.shape != (mol_h2.nao_nr(), mol_h2.nao_nr()):
        raise SystemExit(f"unexpected AO solvent matrix shape: {solvent_matrix.shape}")

    print(f"zero-density energy-error={energy_error:.6e} Ha")
    print(f"zero-density gradient-max-error={gradient_error:.6e} Ha/Bohr")
    print(f"replacement SCF total-energy={total_energy:.15f} Ha")
    print(f"replacement SCF solvent-energy={solvent_energy:.15f} Ha")
    print(f"replacement SCF AO-matrix-shape={solvent_matrix.shape}")
    print(f"replacement SCF gradient-max={np.max(np.abs(total_gradient)):.6e} Ha/Bohr")
    print("PySCF libsolvent PCM adapter smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
