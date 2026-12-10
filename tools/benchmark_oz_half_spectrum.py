#!/usr/bin/env python3
"""Compare the original full-complex OZ solver and the real-FFT solver on one CPU.

Pass the same-release, equally configured builds and the Amber TIP3P XVV.
Each process runs one untimed warmup and then measures a staged solve, including
the complete closure iteration but excluding FFT setup and input parsing.
"""
import argparse
import json
import math
import pathlib
import platform
import statistics
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--baseline", type=pathlib.Path, required=True)
p.add_argument("--candidate", type=pathlib.Path, required=True)
p.add_argument("--xvv", type=pathlib.Path, required=True)
p.add_argument("--grids", nargs="+", type=int, default=[24, 32, 48])
p.add_argument("--samples", type=int, default=5, help="independent paired measurements per grid")
p.add_argument("--threads", type=int, default=1)
p.add_argument("--output", type=pathlib.Path, required=True)
args = p.parse_args()
if min(args.grids) < 4 or args.samples < 1 or args.threads < 1:
    p.error("grids must be >=4; samples and thread count must be positive")

bins = {"baseline": str(args.baseline.resolve()), "candidate": str(args.candidate.resolve())}
flags = ["--kokkos", "--accelerator", "cpu", "--threads", str(args.threads), "--xvv",
         str(args.xvv.resolve()), "--spacing", "1", "--sigma", "1.2", "--epsilon",
         "0.0005", "--charge", "0.001", "--probe-position", "0.17", "0.12", "-0.08",
         "--mix", "0.5", "--tolerance", "1e-7", "--iterations", "5000",
         "--staged", "--warmup", "1", "--repeats", "1"]
report = {"machine": platform.machine(), "platform": platform.platform(),
          "binaries": bins, "flags": flags, "samples": args.samples, "results": []}
for n in args.grids:
    runs = {"baseline": [], "candidate": []}
    for sample in range(args.samples):
        # Alternate first mover to avoid a systematic frequency/temperature bias.
        for variant in (["baseline", "candidate"] if sample % 2 == 0 else ["candidate", "baseline"]):
            cmd = [bins[variant], *flags, "--grid", str(n)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(f"{variant} {n}^3 failed: {run.stderr.strip()}")
            line = next(line for line in run.stdout.splitlines() if "equation=OZ" in line)
            fields = dict(v.strip().split("=", 1) for v in line.split(",") if "=" in v)
            energy, residual, seconds = (float(fields[k]) for k in
                ("energy-eV", "residual", "solve-seconds-per-repeat"))
            if (fields["backend"] != "kokkos" or fields["closure"] != "KH" or
                fields["execution-space"] not in ("Serial", "OpenMP", "Threads") or
                int(fields["host-thread-count"]) != args.threads or
                int(fields["grid-points"]) != n or fields["converged"] != "true" or
                fields["staged"] != "true" or not (0 <= residual <= 1e-7) or
                not math.isfinite(energy) or not (math.isfinite(seconds) and seconds > 0)):
                raise ValueError(f"Unexpected backend, input or convergence: {line}")
            runs[variant].append(dict(energy_eV=energy, residual=residual,
                iterations=int(fields["iterations"]), execution=fields["execution-space"],
                sites=int(fields["sites"]), seconds=seconds,
                response_bytes=int(fields["response-spectrum-local-bytes"])))
    rows = runs["baseline"] + runs["candidate"]
    if len({(r["iterations"], r["execution"], r["sites"]) for r in rows}) != 1:
        raise ValueError(f"{n}^3: solver iterations, execution space or site count differ")
    for variant, xfreq in [("baseline", n), ("candidate", n//2+1)]:
        for r in runs[variant]:
            if r["response_bytes"] != 8*r["sites"]**2*n*n*xfreq:
                raise ValueError(f"{n}^3 {variant}: unexpected radial spectrum size")
    max_energy_delta = max(abs(r["energy_eV"] - rows[0]["energy_eV"]) for r in rows)
    max_residual_delta = max(abs(r["residual"] - rows[0]["residual"]) for r in rows)
    if max_energy_delta > 1e-10 or max_residual_delta > 1e-10:
        raise ValueError(f"{n}^3: materially different energies or convergence defects")
    median = {v: statistics.median(r["seconds"] for r in rr) for v, rr in runs.items()}
    ratio = median["baseline"] / median["candidate"]
    report["results"].append(dict(grid=n, runs=runs, median_seconds=median,
        speedup=ratio, max_energy_difference_eV=max_energy_delta,
        max_residual_difference=max_residual_delta))
    print(f"{n}^3: {median['baseline']:.5f} -> {median['candidate']:.5f} s, "
          f"{ratio:.2f}x, {rows[0]['iterations']} iterations, "
          f"|delta E| <= {max_energy_delta:.3g} eV", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
