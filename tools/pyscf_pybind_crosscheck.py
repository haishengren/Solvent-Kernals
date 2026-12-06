#!/usr/bin/env python3
"""Compare the pybind11 libsolvent PCM energy and analytic gradient with PySCF.

The comparison deliberately uses the *same* SWIG/IEF-PCM discretisation in
both programs and a zero electronic density matrix.  This isolates the
nuclear electrostatic PCM contribution from basis-set, SCF and density
response differences.  The C++ result is reported in eV and eV/Angstrom;
PySCF's Hartree/Bohr values are converted before comparison.

The script is a validation driver, not a PySCF compatibility layer.  It does
not claim that libsolvent replaces PySCF's SCF, AO potential, or electronic
gradient machinery.  A temporary environment containing PySCF and NumPy is
required; neither package is a CPM runtime dependency of libsolvent.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Iterable


def _parse_args() -> argparse.Namespace:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--module-dir",
        default=os.path.join(root, "build", "SolventKernals", "cpu", "libsolvent", "python"),
        help="directory containing the built _libsolvent extension",
    )
    parser.add_argument(
        "--energy-tolerance-ev", type=float, default=1.0e-7,
        help="maximum absolute energy difference in eV",
    )
    parser.add_argument(
        "--gradient-tolerance-ev-per-a", type=float, default=1.0e-6,
        help="maximum componentwise gradient difference in eV/Angstrom",
    )
    parser.add_argument(
        "--distance", type=float, default=3.0,
        help="H--He distance in Angstrom for the non-symmetric test molecule",
    )
    return parser.parse_args()


def _finite_values(values: Iterable[float], label: str) -> None:
    for value in values:
        if not math.isfinite(value):
            raise RuntimeError(f"{label} contains a non-finite value: {value}")


def main() -> int:
    args = _parse_args()
    if not math.isfinite(args.energy_tolerance_ev) or args.energy_tolerance_ev <= 0:
        raise SystemExit("--energy-tolerance-ev must be finite and positive")
    if not math.isfinite(args.gradient_tolerance_ev_per_a) or args.gradient_tolerance_ev_per_a <= 0:
        raise SystemExit("--gradient-tolerance-ev-per-a must be finite and positive")
    if not math.isfinite(args.distance) or args.distance <= 0:
        raise SystemExit("--distance must be finite and positive")

    module_dir = os.path.abspath(args.module_dir)
    if not os.path.isdir(module_dir):
        raise SystemExit(f"pybind module directory does not exist: {module_dir}")
    # CMake's build tree and install tree both place the extension beside the
    # ``libsolvent/__init__.py`` package.  Accept either that package
    # directory or its parent, then exercise the supported package import.
    import_path = (
        os.path.dirname(module_dir)
        if os.path.basename(module_dir) == "libsolvent"
        else module_dir
    )
    sys.path.insert(0, import_path)
    try:
        import libsolvent as ls  # type: ignore
    except ImportError as error:
        raise SystemExit(
            "cannot import libsolvent; build the Python target and pass "
            f"--module-dir (looked in {module_dir})"
        ) from error
    try:
        import numpy as np
        from pyscf import gto
        from pyscf.solvent.pcm import PCM
        from pyscf.data import radii
    except ImportError as error:
        raise SystemExit(
            "PySCF and NumPy are required in a temporary validation environment"
        ) from error

    # PySCF's modified_Bondi table uses 1.1 A for H and the usual 1.4 A for
    # He.  Pass those same radii explicitly to libsolvent and add the same
    # 1.4 A water probe.  H--He is intentionally asymmetric, so the analytic
    # nuclear gradient is nonzero and is a stronger check than a one-centre
    # spherical energy test.
    bohr_to_angstrom = float(radii.BOHR)
    h_radius = 1.1
    he_radius = 1.4
    atoms = [
        ls.Atom(1, 1.0, h_radius, ls.Vec3(0.0, 0.0, 0.0)),
        ls.Atom(2, 2.0, he_radius, ls.Vec3(args.distance, 0.0, 0.0)),
    ]
    molecule = ls.Molecule(atoms)
    solvent = ls.solvent_parameters("water")
    request = ls.SolvationRequest(
        molecule, solvent, ls.ModelKind.IEFPCM, ls.DerivativeLevel.Gradient
    )
    request.continuum_cavity = ls.ContinuumCavity.SWIG
    request.continuum_solver = ls.ContinuumSolver.MatrixFree
    request.swig.lebedev_points = 302
    request.parallel.backend = ls.ParallelBackend.Serial
    cpp = ls.solve(request)
    if len(cpp.gradient) != len(atoms):
        raise RuntimeError(
            f"libsolvent returned {len(cpp.gradient)} gradient rows, expected {len(atoms)}"
        )
    cpp_gradient = np.asarray(
        [[row.x, row.y, row.z] for row in cpp.gradient], dtype=float
    )
    _finite_values([cpp.energy, *cpp_gradient.ravel()], "libsolvent result")

    # Exercise the public PySCF adapter as well as the value-based native API.
    # It should be a lossless unit conversion around the same request.
    adapter_energy_h, adapter_gradient_h_per_bohr = ls.pyscf_pcm(
        [(0.0, 0.0, 0.0), (args.distance, 0.0, 0.0)],
        [1.0, 2.0],
        eps=78.3553,
        probe_radius=1.4,
        derivatives="gradient",
        atomic_numbers=[1, 2],
        radii=[h_radius, he_radius],
        parallel="serial",
    )
    adapter_gradient_h_per_bohr = np.asarray(adapter_gradient_h_per_bohr, dtype=float)
    adapter_energy_error = abs(float(adapter_energy_h * ls.EV_PER_HARTREE) - cpp.energy)
    adapter_gradient_error = float(np.max(np.abs(
        adapter_gradient_h_per_bohr * ls.EV_PER_HARTREE / ls.BOHR_TO_ANGSTROM
        - cpp_gradient
    )))
    if adapter_energy_error > 1.0e-12 or adapter_gradient_error > 1.0e-12:
        raise RuntimeError(
            "pyscf_pcm adapter does not preserve the native solve result: "
            f"energy={adapter_energy_error:.6e} eV, "
            f"gradient={adapter_gradient_error:.6e} eV/A"
        )

    # Use the same cavity and SWIG order in PySCF.  dm=0 removes electronic
    # density contributions while retaining the nuclear charges in PCM.kernel.
    mol = gto.M(
        atom=[("H", (0.0, 0.0, 0.0)), ("He", (args.distance, 0.0, 0.0))],
        basis="sto-3g",
        unit="Angstrom",
        # Remove all electrons so the density matrix is a valid (zero)
        # 2-electron-block shape while PCM still retains the H/He nuclear
        # charges.  The C++ request carries the same nuclear charges directly.
        charge=3,
        spin=0,
        verbose=0,
    )
    reference = PCM(mol)
    reference.method = "IEF-PCM"
    reference.eps = 78.3553
    reference.vdw_scale = 1.0
    reference.r_probe = 1.4
    reference.lebedev_order = 29  # 302 points
    reference.surface_discretization_method = "SWIG"
    dm = np.zeros((mol.nao_nr(), mol.nao_nr()))
    hartree, _ = reference.kernel(dm)
    # PCM.grad returns Hartree/Bohr.  The zero density matrix means this is
    # the nuclear PCM gradient, directly comparable to libsolvent's charges.
    pyscf_gradient = np.asarray(reference.grad(dm), dtype=float)
    hartree_to_ev = 27.211386245988
    energy_ev = float(hartree * hartree_to_ev)
    gradient_ev_per_angstrom = pyscf_gradient * hartree_to_ev / bohr_to_angstrom
    _finite_values([energy_ev, *gradient_ev_per_angstrom.ravel()], "PySCF result")

    energy_error = abs(float(cpp.energy) - energy_ev)
    gradient_error = float(np.max(np.abs(cpp_gradient - gradient_ev_per_angstrom)))
    print(f"PySCF version={getattr(__import__('pyscf'), '__version__', 'unknown')}")
    print(f"libsolvent energy={cpp.energy:.15f} eV")
    print(f"PySCF energy={energy_ev:.15f} eV")
    print(f"energy-absolute-error={energy_error:.6e} eV")
    print(f"pyscf_pcm-adapter-native-energy-error={adapter_energy_error:.6e} eV")
    print(f"pyscf_pcm-adapter-native-gradient-error={adapter_gradient_error:.6e} eV/A")
    print(f"libsolvent gradient (eV/A)=\n{cpp_gradient}")
    print(f"PySCF gradient (eV/A)=\n{gradient_ev_per_angstrom}")
    print(f"gradient-max-absolute-error={gradient_error:.6e} eV/A")
    print(
        "comparison-scope=IEFPCM SWIG 302-point nuclear-only PCM; "
        "electronic SCF/AO response is not compared"
    )
    if energy_error > args.energy_tolerance_ev:
        raise SystemExit(
            f"energy comparison failed: {energy_error:.6e} > "
            f"{args.energy_tolerance_ev:.6e} eV"
        )
    if gradient_error > args.gradient_tolerance_ev_per_a:
        raise SystemExit(
            f"gradient comparison failed: {gradient_error:.6e} > "
            f"{args.gradient_tolerance_ev_per_a:.6e} eV/A"
        )
    print("PySCF pybind energy and analytic-gradient cross-check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
