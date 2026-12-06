#!/usr/bin/env python3
"""Check a small real-XVV OZ problem using direct DFT and Kokkos-FFT.

This is a discretization/backend check, not an Amber free-energy comparison.
Every subprocess log, exact command and input/binary hash is retained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(actual: float, expected: float, tolerance: float, label: str) -> float:
    if not math.isfinite(actual) or not math.isfinite(expected):
        raise ValueError(f"{label}: non-finite result")
    error = abs(actual - expected)
    if error > tolerance * (1 + abs(expected)):
        raise ValueError(f"{label}: {actual} differs from {expected}, error={error}")
    return error


def parse(output: str) -> dict:
    summary = next((line for line in output.splitlines() if "equation=OZ" in line), None)
    if summary is None:
        raise ValueError("missing OZ summary")
    fields = dict(item.strip().split("=", 1) for item in summary.split(",") if "=" in item)
    if fields.get("converged") != "true":
        raise ValueError("OZ did not converge")
    result = {"energy": float(fields["energy-eV"]), "summary": fields}
    for key, prefix in (("gradient", "gradient-eV-per-A="),
                        ("hessian", "hessian-eV-per-A2="),
                        ("potential", "reaction-potential-eV-per-e=")):
        line = next((line for line in output.splitlines() if line.startswith(prefix)), None)
        result[key] = [] if line is None else [float(value) for value in re.split(r"[,\s]+", line[len(prefix):].strip())]
    if not all(math.isfinite(value) for key in ("energy",) for value in [result[key]]) or not all(
            math.isfinite(value) for key in ("gradient", "hessian", "potential") for value in result[key]):
        raise ValueError("non-finite OZ output")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    builds = parser.add_mutually_exclusive_group()
    builds.add_argument("--binary", type=Path,
                        help="one SolventKernals OZ demo for the direct and FFT paths (default: cpu preset)")
    builds.add_argument("--cpu-binary", type=Path,
                        help="separate direct-reference demo; optionally supply --kokkos-binary")
    parser.add_argument("--kokkos-binary", type=Path)
    parser.add_argument("--xvv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--grid", type=int, default=7)
    parser.add_argument("--closures", choices=("kh", "hnc", "both"), default="both")
    parser.add_argument("--long-range", choices=("disabled", "neutral", "ionic"), default="disabled")
    parser.add_argument("--smearing", type=float, default=1.0)
    parser.add_argument("--xvv-k0", action="store_true")
    parser.add_argument("--kh-charge", type=float, default=0.02)
    parser.add_argument("--hnc-charge", type=float, default=0.0)
    args = parser.parse_args()
    if args.kokkos_binary and not args.cpu_binary:
        parser.error("--kokkos-binary must be used with --cpu-binary")
    if not args.cpu_binary:
        demo = args.binary or Path("build/SolventKernals/cpu/libsolvent/libsolvent_rism_oz_demo")
        args.cpu_binary = args.kokkos_binary = demo
    if args.grid < 4 or args.threads < 1:
        parser.error("grid>=4 and threads>=1 are required")
    if not math.isfinite(args.smearing) or args.smearing <= 0 or not all(
            math.isfinite(value) for value in (args.kh_charge, args.hnc_charge)):
        parser.error("smearing must be finite and positive; probe charges must be finite")
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    position = [0.17, 0.12, -0.08]
    charge = 0.02
    shared = ["--xvv", str(args.xvv.resolve()), "--grid", str(args.grid), "--spacing", "1",
              "--sigma", "2", "--epsilon", "0.001", "--iterations", "10000",
              "--tolerance", "1e-8", "--long-range", args.long_range,
              "--smearing", str(args.smearing)]
    if args.xvv_k0:
        shared.append("--xvv-k0")
    environment = os.environ.copy()
    environment.update(OMP_PROC_BIND="spread", OMP_PLACES="threads")
    records = []

    def run(label: str, binary: Path, flags: list[str],
            xyz=position, q=None, derivatives=True) -> dict:
        command = [str(binary.resolve())] + shared + flags + [
            "--probe-position", *map(str, xyz), "--charge", str(charge if q is None else q)]
        if derivatives:
            command += ["--hessian", "--reaction-potential"]
        completed = subprocess.run(command, env=environment, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        (destination / f"{label}.stdout").write_text(completed.stdout)
        (destination / f"{label}.stderr").write_text(completed.stderr)
        record = {"label": label, "command": command, "returncode": completed.returncode}
        records.append(record)
        if completed.returncode != 0:
            raise RuntimeError(f"{label} failed; see {destination / (label + '.stderr')}")
        result = parse(completed.stdout)
        record["result"] = result
        fields = result["summary"]
        is_kokkos = "--kokkos" in flags
        expected_backend = "kokkos" if is_kokkos else "serial"
        expected_threads = args.threads if is_kokkos else 1
        if (fields.get("backend") != expected_backend or
                int(fields["host-thread-count"]) != expected_threads or
                int(fields["grid-points"]) != args.grid or
                fields.get("physics-execution") != fields.get("execution-space") or
                fields.get("xvv-k0") != str(args.xvv_k0).lower()):
            raise ValueError(f"{label}: execution or physical controls differ from the request")
        residual = float(fields["residual"])
        if not math.isfinite(residual) or residual < 0 or residual > 1e-8:
            raise ValueError(f"{label}: invalid closure residual")
        probe_charge = charge if q is None else q
        if args.long_range == "disabled":
            expected_path = "disabled"
        elif is_kokkos and abs(probe_charge) <= 1e-8 * max(1.0, abs(probe_charge)):
            expected_path = "reciprocal-fft"
        else:
            expected_path = "real-space-asymptotic"
        if fields.get("long-range-path") != expected_path:
            raise ValueError(f"{label}: unexpected long-range execution path")
        if derivatives and (len(result["gradient"]) != 3 or len(result["hessian"]) != 9 or len(result["potential"]) != 1):
            raise ValueError(f"{label}: incomplete derivative output")
        return result

    report = {"host": platform.node(), "architecture": platform.machine(),
              "xvv_sha256": sha256(args.xvv), "runs": records, "passed": False,
              "binary_sha256": {key: sha256(path) for key, path in (
                  ("cpu", args.cpu_binary), ("kokkos", args.kokkos_binary)) if path},
              "comparisons": []}
    try:
        for closure in (["kh", "hnc"] if args.closures == "both" else [args.closures]):
            # A coarse charged HNC problem can have unstable linear mixing.
            # Use a neutral HNC fixture and a charged KH fixture; every exact
            # input is retained, and both still check charge perturbations.
            charge = args.kh_charge if closure == "kh" else args.hnc_charge
            flags = ["--mix", "0.5"] if closure == "kh" else ["--hnc", "--mix", "0.1"]
            base = run(f"{closure}-cpu", args.cpu_binary, ["--serial"] + flags)
            candidates = []
            if args.kokkos_binary:
                candidates.append(("kokkos", run(f"{closure}-kokkos", args.kokkos_binary,
                    ["--kokkos", "--threads", str(args.threads)] + flags)))
            for backend, actual in candidates:
                maximum = close(actual["energy"], base["energy"], 1e-7, backend + " energy")
                for key, tolerance in (("gradient", 3e-6), ("hessian", 5e-4), ("potential", 1e-7)):
                    for a, b in zip(actual[key], base[key], strict=True):
                        maximum = max(maximum, close(a, b, tolerance, backend + " " + key))
                report["comparisons"].append({"closure": closure, "backend": backend, "max_error": maximum})
            step = 2e-4
            maximum = 0.0
            for axis in range(3):
                plus, minus = position.copy(), position.copy()
                plus[axis] += step
                minus[axis] -= step
                p = run(f"{closure}-position-{axis}-plus", args.cpu_binary, ["--serial"] + flags, plus, derivatives=False)
                m = run(f"{closure}-position-{axis}-minus", args.cpu_binary, ["--serial"] + flags, minus, derivatives=False)
                numerical = (p["energy"] - m["energy"]) / (2 * step)
                maximum = max(maximum, close(base["gradient"][axis], numerical, 3e-5, "energy gradient"))
            p = run(f"{closure}-charge-plus", args.cpu_binary, ["--serial"] + flags, q=charge + step, derivatives=False)
            m = run(f"{closure}-charge-minus", args.cpu_binary, ["--serial"] + flags, q=charge - step, derivatives=False)
            potential_error = close(base["potential"][0], (p["energy"] - m["energy"]) / (2 * step), 3e-5, "charge potential")
            report["comparisons"].append({"closure": closure, "max_gradient_fd_error": maximum,
                                           "potential_fd_error": potential_error})
        report["passed"] = True
    finally:
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "comparisons": report["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
