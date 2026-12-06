#!/usr/bin/env python3
"""Check RISM input provenance, site presets, and backend/model separation.

The first half is a parser/import check: the C++ XVV loader must report the
expected site count and thermodynamic metadata for the pinned TIP3P and SPC
files.  The second half compares the existing two-site reference-functional
CPU and Kokkos runs.  It is intentionally not presented as an external
physics validation: the reference functional is a numerical backend fixture,
while the XVV files are external bulk-response inputs.  An optional Amber
output pair can be supplied for a physical-model cross-check; that comparison
is reported separately from the backend fixture.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path


KCAL_MOL_TO_EV = 0.0433641153087705


def run(command: list[str]) -> str:
    completed = subprocess.run(command, check=False, text=True,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(command)}\n"
            f"{completed.stdout}")
    return completed.stdout


def key_values(output: str, prefix: str) -> dict[str, str]:
    line = next((item for item in output.splitlines()
                 if item.startswith(prefix)), None)
    if line is None:
        raise RuntimeError(f"missing {prefix!r} in output:\n{output}")
    payload = line[len(prefix):]
    return {key: value for key, value in
            (part.split("=", 1) for part in payload.split(", ")
             if "=" in part)}


def fvalue(values: dict[str, str], name: str) -> float:
    try:
        value = float(values[name])
    except (KeyError, ValueError) as error:
        raise RuntimeError(f"missing/invalid {name} in {values}") from error
    if not math.isfinite(value):
        raise RuntimeError(f"non-finite {name}: {value}")
    return value


def describe(binary: Path, xvv: Path, expected_dielectric: float,
             expected_compressibility: float) -> dict[str, str]:
    values = key_values(run([str(binary), "--xvv", str(xvv), "--serial",
                             "--describe-only"]), "xvv-description=")
    if int(values.get("sites", "-1")) != 2:
        raise RuntimeError(f"{xvv} did not import two sites: {values}")
    if abs(fvalue(values, "temperature-K") - 298.0) > 1e-12:
        raise RuntimeError(f"unexpected temperature for {xvv}: {values}")
    if abs(fvalue(values, "dielectric") - expected_dielectric) > 1e-10:
        raise RuntimeError(f"unexpected dielectric for {xvv}: {values}")
    if abs(fvalue(values, "compressibility-A3") - expected_compressibility) > 1e-10:
        raise RuntimeError(f"unexpected compressibility for {xvv}: {values}")
    if fvalue(values, "reciprocity-max-absolute-error-A-3") > 1e-7:
        raise RuntimeError(f"XVV reciprocity import too large for {xvv}: {values}")
    return values


def reference_backend_pair(cpu_binary: Path, kokkos_binary: Path) -> tuple[float, float, float]:
    cpu = key_values(run([str(cpu_binary), "--serial", "--coupled"]), "equation=")
    kokkos = key_values(run([str(kokkos_binary), "--coupled"]), "equation=")
    if cpu.get("backend") != "serial" or kokkos.get("backend") != "kokkos":
        raise RuntimeError("expected a serial reference and a Kokkos kernel from the current multisite demos")
    cpu_energy = fvalue(cpu, "energy")
    kokkos_energy = fvalue(kokkos, "energy")
    cpu_residual = fvalue(cpu, "residual")
    kokkos_residual = fvalue(kokkos, "residual")
    if cpu.get("converged") != "true" or kokkos.get("converged") != "true":
        raise RuntimeError(f"reference fixture did not converge: CPU={cpu}, Kokkos={kokkos}")
    difference = abs(cpu_energy - kokkos_energy)
    if difference > 1e-9:
        raise RuntimeError(f"CPU/Kokkos reference energy mismatch: {difference}")
    return cpu_energy, kokkos_energy, max(cpu_residual, kokkos_residual)


def long_range_smoke(binary: Path, xvv: Path) -> dict[str, str]:
    """Exercise both finite-box long-range branches on a convergent probe."""
    base = [str(binary), "--xvv", str(xvv), "--serial", "--grid", "5",
            "--tolerance", "1e-8", "--charge", "0.02", "--sigma", "0",
            "--epsilon", "0", "--mix", "0.5", "--iterations", "500",
            "--smearing", "1.0"]
    outputs = {}
    for label, extra in (("neutral", ["--long-range", "neutral"]),
                         ("ionic", ["--long-range", "ionic", "--inverse-debye", "0.4"])):
        values = key_values(run(base + extra), "backend=")
        if values.get("converged") != "true":
            raise RuntimeError(f"{label} long-range probe did not converge: {values}")
        path = values.get("long-range-path", "")
        if path not in {"real-space-asymptotic", "reciprocal-fft"}:
            raise RuntimeError(f"{label} long-range path was not recorded: {values}")
        outputs[f"{label}_energy"] = values.get("energy-eV", "")
        outputs[f"{label}_path"] = path
    return outputs


def external_physics_pair(amber_output: Path,
                          libsolvent_output: Path) -> tuple[float, float, float]:
    """Read one converged Amber 3D-RISM and one libsolvent output.

    Amber reports the 3D-RISM contribution in kcal/mol, whereas the library
    reports eV.  The values are compared as a physical cross-check, separate
    from the CPU/Kokkos backend test above.
    """
    amber_text = amber_output.read_text(encoding="utf-8")
    if "RXRISM converged" not in amber_text:
        raise RuntimeError(f"Amber output did not record convergence: {amber_output}")
    amber_line = next((line for line in amber_text.splitlines()
                       if line.startswith("solutePotentialEnergy")), None)
    if amber_line is None:
        raise RuntimeError(f"missing solutePotentialEnergy in {amber_output}")
    amber_fields = amber_line.split()
    if len(amber_fields) < 3:
        raise RuntimeError(f"malformed solutePotentialEnergy in {amber_output}")
    # The final numeric field is the 3D-RISM contribution.
    amber_energy = float(amber_fields[-1]) * KCAL_MOL_TO_EV

    libsolvent_text = libsolvent_output.read_text(encoding="utf-8")
    libsolvent_values = key_values(libsolvent_text, "backend=")
    if libsolvent_values.get("converged") != "true":
        raise RuntimeError(f"libsolvent output did not converge: {libsolvent_output}")
    libsolvent_energy = fvalue(libsolvent_values, "energy-eV")
    difference = abs(libsolvent_energy - amber_energy)
    relative = difference / max(abs(amber_energy), 1e-30)
    return amber_energy, libsolvent_energy, relative


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-build", type=Path,
                        default=Path("build/SolventKernals/cpu/libsolvent"))
    parser.add_argument("--kokkos-build", type=Path,
                        help="directory containing the Kokkos demo (default: the same build as --cpu-build)")
    parser.add_argument("--reference-dir", type=Path,
                        default=Path("下载的参考文献/rism"))
    parser.add_argument("--oz-binary", type=Path,
                        help="optional OZ demo used for neutral/ionic long-range smoke")
    parser.add_argument("--amber-output", type=Path,
                        help="optional converged Amber rism3d.snglpnt output")
    parser.add_argument("--external-libsolvent-output", type=Path,
                        help="matching libsolvent output for the Amber cross-check")
    args = parser.parse_args()
    cpu_oz = args.cpu_build / "libsolvent_rism_oz_demo"
    cpu_multi = args.cpu_build / "libsolvent_multisite_rism_demo"
    kokkos_multi = (args.kokkos_build or args.cpu_build) / "libsolvent_multisite_rism_demo"
    for path in (cpu_oz, cpu_multi, kokkos_multi,
                 args.reference_dir / "tip3p.xvv",
                 args.reference_dir / "spc.xvv"):
        if not path.exists():
            raise SystemExit(f"missing required validation input: {path}")

    describe(cpu_oz, args.reference_dir / "tip3p.xvv", 78.497,
             2.0439079274754728)
    describe(cpu_oz, args.reference_dir / "spc.xvv", 78.497,
             1.9483643405526700)
    cpu_energy, kokkos_energy, residual = reference_backend_pair(cpu_multi,
                                                                  kokkos_multi)
    print("tip3p_xvv=parsed sites=2 temperature=298K dielectric=78.497")
    print("spc_xvv=parsed sites=2 temperature=298K dielectric=78.497")
    print(f"reference_backend_energy_cpu_eV={cpu_energy:.15g}")
    print(f"reference_backend_energy_kokkos_eV={kokkos_energy:.15g}")
    print(f"reference_backend_energy_abs_diff_eV={abs(cpu_energy-kokkos_energy):.15g}")
    print(f"reference_backend_max_residual={residual:.15g}")
    if args.oz_binary is not None:
        long_range = long_range_smoke(args.oz_binary,
                                      args.reference_dir / "tip3p.xvv")
        print(f"long_range_neutral_path={long_range['neutral_path']}")
        print(f"long_range_neutral_energy_eV={long_range['neutral_energy']}")
        print(f"long_range_ionic_path={long_range['ionic_path']}")
        print(f"long_range_ionic_energy_eV={long_range['ionic_energy']}")
    if (args.amber_output is None) != (args.external_libsolvent_output is None):
        raise SystemExit("--amber-output and --external-libsolvent-output must be supplied together")
    if args.amber_output is not None:
        amber_energy, libsolvent_energy, relative = external_physics_pair(
            args.amber_output, args.external_libsolvent_output)
        print(f"external_amber_energy_eV={amber_energy:.15g}")
        print(f"external_libsolvent_energy_eV={libsolvent_energy:.15g}")
        print(f"external_energy_abs_diff_eV={abs(libsolvent_energy-amber_energy):.15g}")
        print(f"external_energy_relative_diff={relative:.15g}")
        print("external_physics_comparison=completed (AmberTools rism3d.snglpnt; see archived inputs and commands)")
    else:
        print("external_physics_comparison=not-run (pass --amber-output and --external-libsolvent-output for the physical cross-check)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
