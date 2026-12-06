#!/usr/bin/env python3
"""Check IEFPCM sphere discretization convergence toward a PySCF reference."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import argparse
import math

try:
    from pyscf import gto
    from pyscf.solvent.pcm import PCM
    import numpy as np
except ImportError as error:
    raise SystemExit(
        "PySCF is required; install it in a temporary environment or set PYTHONPATH"
    ) from error

root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", nargs="?", default=os.path.join(root, "build", "SolventKernals", "cpu", "libsolvent", "libsolvent_pcm_crosscheck"))
parser.add_argument("--surfaces", default="128,512,2048")
parser.add_argument("--tolerance-ev", type=float, default=1e-2)
parser.add_argument("--swig", action="store_true", help="compare the same 302-point Gaussian/Lebedev scheme")
args = parser.parse_args()
binary = args.binary
try:
    surfaces = [int(value) for value in args.surfaces.split(",")]
except ValueError:
    parser.error("--surfaces must be a comma-separated increasing integer list")
if len(surfaces) < 2 or any(value < 4 for value in surfaces) or surfaces != sorted(set(surfaces)):
    parser.error("at least two increasing surface counts >=4 are required")
if not math.isfinite(args.tolerance_ev) or args.tolerance_ev <= 0:
    parser.error("--tolerance-ev must be finite and positive")
if not os.path.isfile(binary):
    raise SystemExit(f"build libsolvent_pcm_crosscheck first: {binary}")

mol = gto.M(atom="H 0 0 0", basis="sto-3g", charge=1, spin=0,
            unit="Angstrom", verbose=0)
reference = PCM(mol)
reference.method = "IEF-PCM"
reference.eps = 78.3553
reference.vdw_scale = 1.0
reference.r_probe = 1.4
reference.lebedev_order = 29 if args.swig else 17
hartree, _ = reference.kernel(np.zeros((mol.nao_nr(), mol.nao_nr())))
hartree_to_ev = 27.211386245988
reference_ev = hartree * hartree_to_ev

print(f"PySCF IEFPCM = {reference_ev:.15f} eV")
if args.swig:
    output = subprocess.check_output([binary, "--swig"], text=True)
    match = re.search(r"libsolvent-iefpcm-hplus-eV=([-+0-9.eE]+)", output)
    if not match:
        raise SystemExit("libsolvent SWIG cross-check output is missing")
    actual_ev = float(match.group(1))
    difference = abs(actual_ev - reference_ev)
    # The schemes and grid now agree. Keep a separate explicit 5e-6 eV
    # condition; do not replace the hard-sphere refinement criterion below.
    print(f"SWIG 302: energy={actual_ev:.15f} eV, absolute-error={difference:.6e} eV")
    if not math.isfinite(difference) or difference > 5e-6:
        raise SystemExit("SWIG sphere cross-check failed")
    print("SWIG sphere cross-check passed (absolute-error tolerance=5e-6 eV)")
    raise SystemExit(0)
previous = math.inf
for surface in surfaces:
    output = subprocess.check_output([binary, "--surface", str(surface)], text=True)
    match = re.search(r"libsolvent-iefpcm-hplus-eV=([-+0-9.eE]+)", output)
    if not match:
        raise SystemExit("libsolvent PCM cross-check output is missing")
    actual_ev = float(match.group(1))
    difference = abs(actual_ev - reference_ev)
    if not math.isfinite(actual_ev) or not math.isfinite(difference):
        raise SystemExit("non-finite PCM result")
    print(f"MatrixFree surface={surface}: energy={actual_ev:.15f} eV, absolute-error={difference:.6e} eV")
    if difference >= previous:
        raise SystemExit("PCM discretization error did not decrease")
    previous = difference
# This point collocation and PySCF's Gaussian/Lebedev surface have different
# finite-resolution errors. The old radial approximation's 5e-6 eV condition
# does not validate the boundary equation. Require refinement and a stated
# final absolute error instead of silently claiming that old precision.
print(f"final absolute-error tolerance={args.tolerance_ev:.6e} eV")
if previous > args.tolerance_ev:
    raise SystemExit("PCM discretization convergence check failed")
print("PCM discretization convergence check passed")
