#!/usr/bin/env python3
"""Compare an eV energy-window target to a strict algebraic COSMO solve, on the same backend."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import subprocess

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--space",choices=("OpenMP","Cuda","Serial"),required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--samples",type=int,default=4)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if min(a.threads,a.samples)<1: p.error("threads and samples must be positive")
    data={"samples":a.samples,"threads":a.threads,"space":a.space,"cases":[]}
    for copies in (1,2):
        for target in (1e-5,1e-8):
            runs={"bound":[],"residual":[]}
            margin=None
            for sample in range(a.samples):
                for method in (("bound","residual") if sample%2==0 else ("residual","bound")):
                    cmd=[str(a.binary.resolve()),"--bench",str(copies),str(a.threads),str(target),method]
                    out=subprocess.run(cmd,text=True,capture_output=True,check=True)
                    r=json.loads(next(l for l in out.stdout.splitlines() if l.startswith("{")))
                    if (r["space"]!=a.space or r["method"]!=method or r["copies"]!=copies or
                        (a.space=="OpenMP" and r["concurrency"]!=a.threads) or not (0<r["seconds"]<math.inf)):
                        raise ValueError(f"unexpected execution path: {r}")
                    runs[method].append(r)
                b=runs["bound"][-1]; e=runs["residual"][-1]["energy_eV"]
                if not (b["floor"]>0 and 0<=b["width_eV"]<=target and b["low_eV"]<=e<=b["high_eV"]):
                    raise ValueError(f"missed window or reference: {b} vs {e}")
                d=min(e-b["low_eV"],b["high_eV"]-e)
                margin=d if margin is None else min(d,margin)
            times={k:median(r["seconds"] for r in v) for k,v in runs.items()}
            data["cases"].append(dict(copies=copies,target_width_eV=target,min_reference_margin_eV=margin,
                                      median_seconds=times,runs=runs))
            a.output.parent.mkdir(parents=True,exist_ok=True)
            a.output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
            print(copies,target,times,margin,flush=True)
if __name__=="__main__": main()
