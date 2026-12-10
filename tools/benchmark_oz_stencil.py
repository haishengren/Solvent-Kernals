#!/usr/bin/env python3
"""Ablate initial fields for complete fixed-grid, finite-difference OZ Hessians."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import subprocess

MODES = ["independent", "copy-direct", "reflect-direct", "closure-transport", "projected-closure"]
# Probe XYZ in Å, charges in e, epsilon in eV. The probe is off the grid.
CASES = [
    ("tip3p-kh-neutral", "tip3p", "KH", 3.4, 0.006, 0.0),
    ("tip3p-kh-charged", "tip3p", "KH", 2.5, 0.003, 0.02),
    ("spc-hnc-neutral", "spc", "HNC", 1.2, 0.0005, 0.0),
]

def solve(args, case, mode, tol, warmup):
    label, solvent, closure, sigma, epsilon, charge = case
    flags = ["--kokkos", "--accelerator", args.backend, "--threads", str(args.threads),
             "--xvv", str(getattr(args, solvent).resolve()), "--grid", str(args.grid),
             "--spacing", "1", "--probe-position", "0.17", "0.12", "-0.08",
             "--sigma", str(sigma), "--epsilon", str(epsilon), "--charge", str(charge),
             "--diis", "--mix", "1", "--diis-history", "8", "--tolerance", str(tol),
             "--iterations", "8000", "--hessian", "--reaction-potential", "--staged",
             "--hessian-seed", mode, "--warmup", str(warmup), "--repeats", "1"]
    if closure == "HNC":
        flags.append("--hnc")
    out = subprocess.check_output([str(args.binary.resolve()), *flags], text=True)
    fields = dict(f.strip().split("=", 1) for f in next(
        l for l in out.splitlines() if "equation=OZ" in l).split(",") if "=" in f)
    def vector(key):
        return [float(v) for v in next(l for l in out.splitlines()
                if l.startswith(key+"=")).split("=", 1)[1].split()]
    hessian = vector("hessian-eV-per-A2")
    result = dict(energy=float(fields["energy-eV"]), hessian=hessian,
                  base=int(fields["iterations"]), plus=int(fields["plus-iterations"]),
                  minus=int(fields["minus-iterations"]), residual=float(fields["residual"]),
                  displaced_residual=float(fields["max-displaced-residual"]),
                  seconds=float(fields["solve-seconds-per-repeat"]),
                  execution=fields["execution-space"], threads=int(fields["host-thread-count"]),
                  accepted_projections=int(fields["projected-starts"]))
    cpu_run = result["execution"] in ("Serial","OpenMP","Threads") and result["threads"]==args.threads
    placed = cpu_run if args.backend=="cpu" else result["execution"].lower()=="cuda"
    if not (fields["hessian-seed"]==mode and fields["converged"]=="true" and
            fields["closure"]==closure and fields["acceleration"]=="diis" and
            int(fields["sites"])==2 and int(fields["grid-points"])==args.grid and placed and
            len(hessian)==9 and all(map(math.isfinite,hessian)) and
            0<=result["residual"]<=tol and 0<=result["displaced_residual"]<=tol and
            0<result["seconds"]<math.inf and min(result["plus"],result["minus"])>=3 and
            math.isfinite(result["energy"]) and
            0<=result["accepted_projections"]<=(6 if mode=="projected-closure" else 0)):
        raise ValueError(f"{label} {mode}: incorrect controls, convergence, fields or diagnostics")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("binary","tip3p","spc","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--backend",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--grid",type=int,default=20)
    p.add_argument("--samples",type=int,default=5,help="5 rotates all five modes through every execution-order slot")
    args=p.parse_args()
    if min(args.samples,args.threads)<1 or args.grid<4:p.error("invalid grid, threads or samples")
    data={"grid":args.grid,"spacing_A":1.0,"threads":args.threads,"backend":args.backend,
          "DIIS_history":8,"mixing":1.0,"tolerance":1e-10,"reference_tolerance":1e-12,
          "step_A":0.0002,"warmups_per_process":1,"samples":args.samples,"cases":[]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for case in CASES:
        ref=solve(args,case,"independent",1e-12,0)
        rows={m:[] for m in MODES}
        for repeat in range(args.samples):
            slot=repeat%len(MODES)
            order=MODES[slot:]+MODES[:slot]
            for m in order:
                run=solve(args,case,m,1e-10,1)
                error=max(abs(x-y) for x,y in zip(run["hessian"],ref["hessian"]))
                run["max_hessian_error_eV_A2"]=error
                run["order"]=order.index(m)
                if error>2e-6:
                    raise ValueError(f"{case[0]} {m}: Hessian differs from tight reference by {error:g} eV/A^2")
                rows[m].append(run)
        if len({r["base"] for runs in rows.values() for r in runs}) != 1:
            raise ValueError("different central-geometry iteration counts")
        summary={m:median(r["seconds"] for r in runs) for m,runs in rows.items()}
        data["cases"].append(dict(label=case[0],xvv=case[1],closure=case[2],sigma_A=case[3],
            epsilon_eV=case[4],charge_e=case[5],tight_reference=ref,runs=rows,median_seconds=summary))
        args.output.write_text(json.dumps(data,indent=2)+"\n")
        print(case[0],", ".join(f"{m} {summary[m]:.5f}s/{rows[m][0]['plus']}+{rows[m][0]['minus']}"
                              for m in MODES),flush=True)
if __name__=="__main__":
    main()
