#!/usr/bin/env python3
"""Compare the libsolvent PySCF SCF adapter with PySCF PCM on H2.

This is a bridge validation rather than a claim of bitwise equivalence: the
native solver receives the AO density through a PySCF numerical grid and
projects its fixed-cavity reaction potential back to the AO basis. The grid
level and gradient tolerance are explicit so moving-grid/AO response limits
remain visible.
"""
from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", default=os.path.join(root, "build", "SolventKernals", "cpu", "libsolvent", "python"))
    parser.add_argument("--grid-level", type=int, default=2)
    parser.add_argument("--energy-tolerance-ev", type=float, default=1.0e-5)
    # The native analytic derivative holds the supplied AO-density quadrature
    # fixed while differentiating nuclei. PySCF additionally differentiates
    # the moving AO/grid representation (Pulay response), so this bridge gate
    # is deliberately looser than the nuclear-only SWIG cross-check.
    parser.add_argument("--gradient-tolerance-ev-per-a", type=float, default=5.0e-2)
    args = parser.parse_args()
    if args.grid_level < 0:
        raise SystemExit("--grid-level must be nonnegative")
    module_dir = os.path.abspath(args.module_dir)
    sys.path.insert(0, module_dir)
    try:
        import numpy as np
        import libsolvent as ls
        from pyscf import gto, scf
        from pyscf.solvent import pcm
    except ImportError as error:
        raise SystemExit("libsolvent, PySCF and NumPy are required") from error

    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g",
                unit="Angstrom", verbose=0)

    reference_solvent = pcm.PCM(mol)
    reference_solvent.method = "IEF-PCM"
    reference_solvent.eps = 78.3553
    reference_solvent.vdw_scale = 1.0
    reference_solvent.r_probe = 1.4
    reference_solvent.lebedev_order = 29
    reference_solvent.surface_discretization_method = "SWIG"
    reference = pcm.pcm_for_scf(scf.RHF(mol), reference_solvent)
    reference.conv_tol = 1.0e-10
    reference_energy = reference.kernel()
    reference_gradient = np.asarray(reference.nuc_grad_method().kernel())
    reference_pcm_energy = float(reference.with_solvent.e)

    native_solvent = ls.LibSolventPCM(mol)
    native_solvent.grid_level = args.grid_level
    native = native_solvent.pcm_for_scf(scf.RHF(mol))
    native.conv_tol = 1.0e-10
    native_energy = native.kernel()
    native_gradient = np.asarray(native.nuc_grad_method().kernel())
    native_pcm_energy = float(native.with_solvent.e)

    hartree_to_ev = ls.EV_PER_HARTREE
    bohr_to_angstrom = ls.BOHR_TO_ANGSTROM
    total_error = abs(float(native_energy - reference_energy) * hartree_to_ev)
    pcm_error = abs(native_pcm_energy - reference_pcm_energy) * hartree_to_ev
    gradient_error = float(np.max(np.abs(native_gradient - reference_gradient)))
    gradient_error_ev_a = gradient_error * hartree_to_ev / bohr_to_angstrom
    print(f"grid-level={args.grid_level}")
    print(f"libsolvent-total-energy={native_energy:.15f} Ha")
    print(f"pyscf-total-energy={reference_energy:.15f} Ha")
    print(f"total-energy-absolute-error={total_error:.6e} eV")
    print(f"libsolvent-pcm-energy={native_pcm_energy:.15f} Ha")
    print(f"pyscf-pcm-energy={reference_pcm_energy:.15f} Ha")
    print(f"pcm-energy-absolute-error={pcm_error:.6e} eV")
    print(f"gradient-max-absolute-error={gradient_error_ev_a:.6e} eV/A")
    print("comparison-scope=H2 STO-3G RHF, SWIG 302-point IEFPCM, AO-density grid bridge")
    print("gradient-scope=fixed-cavity nuclear gradient; moving-grid/AO response is not included")
    if total_error > args.energy_tolerance_ev or pcm_error > args.energy_tolerance_ev:
        raise SystemExit("SCF PCM energy comparison failed")
    if gradient_error_ev_a > args.gradient_tolerance_ev_per_a:
        raise SystemExit("SCF PCM gradient comparison failed")
    print("PySCF SCF PCM bridge cross-check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
