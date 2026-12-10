#!/usr/bin/env python3
"""Compare full RISM Hessians or one non-axis Hessian action on a shared input."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import subprocess

MODES = ("tangent", "direct-diis", "reflect", "closure", "projected")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "tip3p", "spc", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--space", choices=("OpenMP", "Cuda", "Serial"), required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--grid", type=int, default=20)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--observable", choices=("hessian", "action"), default="hessian")
    a = p.parse_args()
    action = a.observable == "action"
    modes = ("tangent-hvp", "direct-diis-hvp", "displaced-hvp") if action else MODES
    field = "hessian_vector_eV_A2" if action else "hessian_eV_A2"
    if min(a.samples, a.threads) < 1 or a.grid < 4:
        p.error("invalid grid, threads or samples")
    report = dict(observable=a.observable, grid=a.grid, spacing_A=1.0, requested_threads=a.threads, space=a.space,
                  samples=a.samples, nonlinear_max_defect=1e-11, tangent_relative_tolerance=1e-10,
                  finite_difference_step_A=2e-4, warmups_per_process=1, cases=[])
    if action:
        report["direction"] = [[.53,-.38,.26],[-.21,.42,.17]]
    for cls, solvent in (("KH", "tip3p"), ("HNC", "spc")):
        runs = {mode: [] for mode in modes}
        for i in range(a.samples):
            order = modes[i % len(modes):] + modes[:i % len(modes)]
            for place, mode in enumerate(order):
                cmd = [str(a.binary.resolve()), "--bench", str(getattr(a, solvent).resolve()), cls,
                       str(a.grid), mode, str(a.threads)]
                raw = subprocess.check_output(cmd, text=True)
                row = json.loads(next(s for s in raw.splitlines() if s.startswith("{")))
                d = row["defect"]
                lr = mode.startswith(("tangent","direct-diis"))
                if not (row["space"] == a.space and row["mode"] == mode and row["closure"] == cls
                        and row["grid"] == a.grid and (row["base_steps"] == 0 if mode=="displaced-hvp" else row["base_steps"] > 0)
                        and (a.space != "OpenMP" or row["threads"] == a.threads)
                        and 0 < row["seconds"] < math.inf and 0 <= d <= (1e-10 if lr else 1e-11)
                        and len(row[field]) == (6 if action else 36)
                        and all(map(math.isfinite, row[field]))
                        and (row["displaced_steps"] == 0 if lr else row["displaced_steps"] >= (2 if action else 12))
                        and (row["chi_applications"] >= row["linear_steps"] > 0 if lr else
                             row["chi_applications"] == row["linear_steps"] == 0)):
                    raise RuntimeError(f"incorrect numerical, iteration or backend controls: {row}")
                row["order"] = place
                runs[mode].append(row)
        ref = runs[modes[0]][0]
        for mode in modes:
            for row in runs[mode]:
                dev = max(abs(x-y) for x,y in zip(row[field], ref[field]))
                row["max_difference_from_implicit_eV_A2"] = dev
                if ((mode!="displaced-hvp" and abs(row["energy_eV"]-ref["energy_eV"]) > 2e-10) or
                        dev > (5e-9 if mode.startswith(("tangent","direct-diis")) else 5e-6)):
                    raise RuntimeError(f"{cls} {mode}: Hessian or base energy mismatch; max diff {dev}")
        times = {mode: median(r["seconds"] for r in runs[mode]) for mode in modes}
        report["cases"].append(dict(solvent=solvent, closure=cls, median_seconds=times, runs=runs))
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(cls, times, flush=True)


if __name__ == "__main__":
    main()
