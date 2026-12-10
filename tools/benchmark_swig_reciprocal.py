#!/usr/bin/env python3
"""Time complete SWIG solves with independent, fused, and reference-sphere inverse actions."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import subprocess

MODES = ("gmres", "separate", "paired", "paired-sphere")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--space", required=True, choices=("OpenMP", "Cuda", "Serial"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.threads, args.samples) < 1:
        parser.error("threads and samples must be positive")
    binary = str(args.binary.resolve())
    report = dict(execution_space=args.space, threads=args.threads, samples=args.samples,
                  timing="one timed electrostatic solve after one warmup in each process", cases=[])
    # Vary both size and dielectric: the two original RHS align at the conductor limit.
    for copies, eps, kind in [(1, 2., "potential"), (2, 78.3553, "gradient"),
                              (4, 78.3553, "potential")]:
        runs = {k: [] for k in MODES}
        first = None
        err = dict(energy_eV=0., gradient_eV_per_A=0., potential_eV_per_e=0.)
        for sample in range(args.samples):
            start = sample % len(MODES)
            for mode in MODES[start:]+MODES[:start]:
                command = [binary, "--bench", mode, str(copies), str(args.threads), str(eps), kind]
                proc = subprocess.run(command, text=True, capture_output=True)
                if proc.returncode:
                    raise RuntimeError(" ".join(command)+": "+proc.stderr.strip())
                row = json.loads(next(l for l in proc.stdout.splitlines() if l.startswith("{")))
                if (row["space"] != args.space or
                    (args.space == "OpenMP" and row["concurrency"] != args.threads) or
                    row["mode"] != mode or not (0 <= row["residual"] <= 1e-10) or
                    not (0 < row["seconds"] < math.inf) or len(row["phi"]) != 3*copies or
                    len(row["gradient"]) != (9*copies if kind == "gradient" else 0)):
                    raise ValueError(f"Wrong execution path, precision or output shape: {row}")
                if first is None:
                    first = row
                for k, field in [("energy_eV","energy"),("gradient_eV_per_A","gradient"),
                                 ("potential_eV_per_e","phi")]:
                    a,b=(row[field],first[field])
                    delta=[abs(a-b)] if field=="energy" else [abs(x-y) for x,y in zip(a,b)]
                    if any(not math.isfinite(x) or x>1e-8 for x in delta):
                        raise ValueError(f"{mode}: {field} differs from GMRES by {delta}")
                    err[k] = max([err[k]]+delta)
                runs[mode].append(row)
        times = {k:median(r["seconds"] for r in v) for k,v in runs.items()}
        report["cases"].append(dict(water_molecules=copies,dielectric=eps,requested=kind,
                                    median_seconds=times,max_differences=err,runs=runs))
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(copies,eps,kind,times,err,flush=True)

if __name__ == "__main__":
    main()
