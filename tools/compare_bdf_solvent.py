#!/usr/bin/env python3
"""Independent gas/solution RHF jobs with an already-installed BDF (Linux)."""
import argparse
from collections import Counter
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import subprocess
import sys
import time

WATER = (("O", 0., 0., 0.), ("H", .75716, 0., .58626), ("H", -.75716, 0., .58626))
SYSTEMS = {
    "water": WATER,
    "formaldehyde": (("C", 0., 0., 0.), ("O", 0., 0., 1.21),
                     ("H", .938, 0., -.592), ("H", -.938, 0., -.592)),
    "fluoride": (("F", 0., 0., 0.),),
    "water4": tuple((el, x + 4.*j, y, z) for j in range(4) for el, x, y, z in WATER),
}
RADII = {"O": 1.52, "C": 1.7, "H": 1.2, "F": 1.47}
BUILTIN_AOS = {"O": 14, "C": 14, "H": 2, "F": 14}
BOHR_ANGSTROM = 0.529177210903
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


def deck(system, solution, audit=False, dielectric=78.3553):
    coords = "\n".join(" {} {:.5f} {:.5f} {:.5f}".format(*atom) for atom in SYSTEMS[system])
    charge = -1 if system == "fluoride" else 0
    s = (f"$compass\nTitle\n {system}\nBasis\n 6-31GP\nGeometry\n{coords}\nEnd geometry\n"
         f"nosymm\nunit\n ang\n$end\n$xuanyuan\n$end\n$scf\nRHF\ncharge\n {charge}\n"
         "spinmulti\n 1\nthreshconv\n 1.d-10 1.d-8\n")
    if solution:
        s += (f"solvent\n user\ndielectric\n {dielectric:.12g}\nsolmodel\n cpcm\ncosmofactork\n 0.0\n"
              "cavity\n swig\nvdwscale\n 1.0\nradii\n H=1.20 C=1.70 O=1.52 F=1.47\n"
              f"acidhradius\n 1.2\ncavityngrid\n 302\nsolventprt\n {7 if audit else 3}\n")
    return s + "$end\n"


def match(pattern, string):
    m = re.search(pattern, string, re.M)
    if not m:
        raise ValueError("Missing evidence: " + pattern)
    return m.group(1)


def parse(work, system, solution, audit, dielectric):
    log = (work / "stdout.log").read_text(errors="replace")
    punch = (work / "job.datapunch").read_text()
    for label in ("Congratulations! BDF normal termination", "End running module scf", "Final scf result"):
        if label not in log:
            raise ValueError(f"{work}: {label} absent")
    total = float(match(r"^SCFENERGY\s+([-\.0-9]+)", punch))
    nao = int(match(r"^\s*Total number of basis functions:\s*(\d+)", log))
    if nao != sum(BUILTIN_AOS[atom[0]] for atom in SYSTEMS[system]):
        raise ValueError("Unexpected basis-function count (requires spherical 5d)")
    iterations = re.findall(r"^\s*(\d+)\s+\d+\s+[\d.]+\s+(-[\d.]+)\s+[-\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+ *$", log, re.M)
    if not iterations or abs(float(iterations[-1][1]) - total) > 1.0e-8:
        raise ValueError("Final iteration table and reported SCF energy disagree")
    result = {"scf_total_Eh": total, "spherical_aos": nao, "scf_cycles": int(iterations[-1][0]),
              "scf_iteration_wall_s": float(match(r"SCF iteration time:\s*[\d.]+ S\s*[\d.]+ S\s*([\d.]+) S", log)),
              "scf_module_wall_s": float(match(r"Timing of SCF calculation\s+CPU TIME\(S\)\s+SYSTEM TIME\(S\)\s+WALL TIME\(S\)\s+[\d.]+\s+[\d.]+\s+([\d.]+)", log))}
    if solution:
        for label in ("Method: CPCM", "Method of tessellation: SWIG", "Accuracy of Mesh: User-defined(302)"):
            if label not in log:
                raise ValueError(f"Unexpected solvent model: {label} absent")
        if abs(float(match(r"Dielectric constant:\s*([\d.]+)", log)) - dielectric) > 1.e-8:
            raise ValueError("Dielectric mismatch")
        result.update(tesserae=int(match(r"Number of tesseraes:\s*(\d+)", log)),
                      E_sol_Eh=float(match(r"^\s*E_sol\s*=\s*([-\d.]+)", log)),
                      E_sol_kcal_mol=float(match(r"electrostatic contribution to the sol energy\(kcal/mol\):\s*([-\d.]+)", log)),
                      pcm_init_wall_s=float(match(r"Timing\(cpu\|sys\|wall, s\):\s*[\d.]+\s+[\d.]+\s+([\d.]+)", log)))
        if audit:
            raw = match(r"Radius of curvatures of tesseraes:\s*\n([^\n]+)", log)
            histogram = Counter(round(float(token)*BOHR_ANGSTROM, 5) for token in raw.split())
            if (sum(histogram.values()) != result["tesserae"]
                    or set(histogram) != {RADII[a[0]] for a in SYSTEMS[system]}):
                raise ValueError("Output surface radii differ from the requested physical cavity")
            result["tesserae_by_measured_radius_A"] = dict(histogram)
    elif "Method: CPCM" in log or "electrostatic contribution to the sol energy" in log:
        raise ValueError("Gas job unexpectedly included solvent")
    return result


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True, help="new private working directory")
    p.add_argument("--cpu", type=int, required=True, help="one allowed logical CPU")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--systems", choices=tuple(SYSTEMS), nargs="+", default=list(SYSTEMS))
    p.add_argument("--dielectric", type=float, default=78.3553)
    p.add_argument("--no-radius-output", action="store_true",
                   help="use for BDF releases that cap SolventPrt at 3 and do not print tessera radii")
    p.add_argument("--solution-only", action="store_true", help="e.g. a separate dielectric check")
    args = p.parse_args()
    if not math.isfinite(args.dielectric) or args.dielectric <= 1.:
        p.error("dielectric must be finite and greater than one")
    if args.repeats < 1:
        p.error("repeats must be positive")
    os.umask(0o077)
    root = args.work.resolve()
    root.mkdir(mode=0o700)
    os.sched_setaffinity(0, {args.cpu})
    driver = Path(os.environ["BDFHOME"]).resolve() / "sbin/bdfdrv.py"
    version = match(r"^commit (\w+)", (driver.parents[1] / "VERSION").read_text())
    model = match(r"^model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
    siblings = Path(f"/sys/devices/system/cpu/cpu{args.cpu}/topology/thread_siblings_list").read_text().strip()
    conditions = {"bdf_version": version, "dielectric": args.dielectric,
                  "radius_print_requested": not args.no_radius_output, "cpu": model, "logical_cpu": args.cpu, "smt_siblings": siblings,
                  "load_average_before": os.getloadavg(), "nice": os.getpriority(os.PRIO_PROCESS, 0),
                  "thread_environment": {v: "1" for v in THREAD_VARS}}
    env = dict(os.environ, **conditions["thread_environment"])
    _, hard = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
    cases = list(product(args.systems, (True,) if args.solution_only else (False, True)))
    rows = []
    for repeat in range(args.repeats + 1):
        order = list(cases)
        random.Random(20261210 + repeat).shuffle(order)
        for system, solution in order:
            phase = "solution" if solution else "gas"
            work = root / f"{repeat}_{system}_{phase}"
            work.mkdir()
            scratch = work / "scratch"
            scratch.mkdir()
            audit = repeat == 0 and not args.no_radius_output
            (work / "job.inp").write_text(deck(system, solution, audit, args.dielectric))
            with (work / "stdout.log").open("wb") as output:
                start = time.perf_counter()
                cp = subprocess.run([sys.executable, str(driver), "job.inp"], cwd=str(work),
                                    env=dict(env, BDF_TMPDIR=str(scratch)), stdout=output, stderr=subprocess.STDOUT)
                elapsed = time.perf_counter() - start
            cp.check_returncode()
            try:
                record = parse(work, system, solution, audit, args.dielectric)
            except (ValueError, OSError) as exc:
                raise RuntimeError(f"Rejected {work}; inspect private stdout.log") from exc
            record.update(system=system, phase=phase, repeat=repeat, driver_wall_s=round(elapsed, 6))
            rows.append(record)
            print(f"{repeat} {system} {phase}: {elapsed:.3f} s", flush=True)
            (root / "measurements.json").write_text(json.dumps(
                {"environment": dict(conditions, load_average_after=os.getloadavg()), "runs": rows},
                indent=2, allow_nan=False) + "\n")
    for system, solution in cases:
        calc = [r["scf_total_Eh"] for r in rows if r["system"] == system and (r["phase"] == "solution") == solution]
        if max(calc)-min(calc) > 1.e-8 or not all(map(math.isfinite, calc)):
            raise RuntimeError(f"Unstable SCF energy: {system} {solution}")


if __name__ == "__main__":
    run()
