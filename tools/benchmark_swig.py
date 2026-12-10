#!/usr/bin/env python3
"""Compare two builds of the same SWIG benchmark; write one CSV row per timed solve group."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

MATCH = ("backend", "execution-space", "host-thread-count", "model", "cavity", "solver",
         "molecules", "fixed-surface-points", "zero-exposure-points", "derivatives",
         "gmres-restart", "warmup-solves", "repeats")
FIELDS = ("sample", "order", "build", "workload", *MATCH, "seconds-per-solve",
          "iterations", "residual", "energy", "max-gradient-norm", "phi")


def run(binary, copies, workload, args):
    command = [str(binary), "--model", "iefpcm", "--swig", "--matrix-free",
               "--molecules", str(copies), "--warmup", "1", "--repeats", str(args.repeats),
               "--threads", str(args.threads), "--accelerator", "cpu"]
    if workload == "gradient-phi":
        command.extend(("--gradient", "--reaction-potential"))
    stdout = subprocess.check_output(command, text=True)
    line = next(line for line in stdout.splitlines() if line.startswith("backend="))
    result = dict(field.split("=", 1) for field in line.split(", "))
    phi = []
    if workload == "gradient-phi":
        phi_line = next(line for line in stdout.splitlines()
                        if line.startswith("reaction-potential-eV-per-e="))
        phi = [float(x) for x in phi_line.split("=", 1)[1].split()]
        if len(phi) != 3 * copies:
            raise ValueError("incomplete reaction potential")
    elapsed = float(result["seconds"]) / args.repeats
    numbers = [float(result[k]) for k in ("energy", "max-gradient-norm", "residual")] + phi
    if not (result["converged"] == "true" and float(result["residual"]) <= 1e-10
            and elapsed > 0 and math.isfinite(elapsed) and all(map(math.isfinite, numbers))):
        raise ValueError("unconverged, nonfinite or invalid benchmark: " + line)
    if result["backend"] != "kokkos" or int(result["host-thread-count"]) != args.threads:
        raise ValueError("benchmark did not use the requested Kokkos CPU worker count: " + line)
    return {**result, "seconds-per-solve": elapsed, "phi": phi}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--csv", type=Path, required=True, help="one row per build and sample")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--molecules", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--workloads", choices=["energy", "gradient-phi"], nargs="+",
                        default=["energy", "gradient-phi"])
    parser.add_argument("--samples", type=int, default=3, help="paired AB/BA rounds per workload")
    parser.add_argument("--repeats", type=int, default=1, help="timed solves after one warm-up")
    args = parser.parse_args()
    if min(args.samples, args.repeats, args.threads, *args.molecules) < 1:
        parser.error("counts must be positive")
    binaries = {"base": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    print("CPU affinity: OMP_PROC_BIND=%s OMP_PLACES=%s" %
          (os.getenv("OMP_PROC_BIND"), os.getenv("OMP_PLACES")), file=sys.stderr)
    with args.csv.open("w", newline="") as output:
        writer = csv.DictWriter(output, FIELDS, extrasaction="ignore")
        writer.writeheader()
        for copies in args.molecules:
            for workload in args.workloads:
                times = {"base": [], "candidate": []}
                maximum = [0.0, 0.0, 0.0]
                for sample in range(args.samples):
                    pair = {}
                    order = ["base", "candidate"] if sample % 2 == 0 else ["candidate", "base"]
                    for position, name in enumerate(order):
                        result = run(binaries[name], copies, workload, args)
                        times[name].append(result["seconds-per-solve"])
                        writer.writerow({**result, "sample": sample + 1, "order": position + 1,
                                         "build": name, "workload": workload, "phi": json.dumps(result["phi"])})
                        output.flush()
                        pair[name] = result
                    base, candidate = pair["base"], pair["candidate"]
                    if any(base[k] != candidate[k] for k in MATCH):
                        raise ValueError("builds did not run matching workloads")
                    errors = [abs(float(base[k]) - float(candidate[k])) for k in ("energy", "max-gradient-norm")]
                    errors.append(max((abs(x-y) for x, y in zip(base["phi"], candidate["phi"])), default=0.0))
                    if any(error > 1e-8 for error in errors):
                        raise ValueError("solvation observables differ: " + str(errors))
                    maximum = list(map(max, zip(maximum, errors)))
                b, c = median(times["base"]), median(times["candidate"])
                print(f"{copies} water / {workload} / {args.threads} threads: "
                      f"baseline {b:.6f} s, candidate {c:.6f} s, {b/c:.3f}x; "
                      f"max |dE|, |d(max|G|)|, |dPhi| = {maximum}", flush=True)


if __name__ == "__main__":
    main()
