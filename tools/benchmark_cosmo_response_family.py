#!/usr/bin/env python3
"""Compare prepared COSMO charge maps with independent and reusable full solves.

Runs are serial in wall time. Set CPU affinity outside the script and pass the
actual Kokkos space. --dense-blas requires NumPy, SciPy and a CPU BLAS (on the
GPU it is clearly labeled as a host alternative). Full-solve references are
always checked, even when --dense-blas is omitted.
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter


def dense_blas(surface):
    import numpy as np
    from scipy import linalg, special
    from scipy.spatial.distance import cdist

    t = perf_counter()
    p = np.asarray(surface["surface"])
    x, f, z = p[:, :3], p[:, 3], p[:, 4]
    s = np.asarray(surface["sources"])
    scale = np.sqrt(f / (np.sqrt(2 / np.pi) * z))
    def g(rad, exponent):
        v = np.zeros_like(rad)
        nz = rad > 0
        np.divide(special.erf(exponent * rad), rad, out=v, where=nz)
        v[~nz] = np.broadcast_to(2*exponent / np.sqrt(np.pi), rad.shape)[~nz]
        return v
    # Column tiles keep temporary geometry O(96*N), not O(N^2). Only the
    # lower triangle is assembled; POTRF may overwrite this Fortran-order array.
    n = len(p)
    a = np.empty((n,n),dtype=np.float64,order="F")
    for lo in range(0,n,96):
        hi = min(lo+96,n)
        radius = cdist(x[lo:],x[lo:hi])
        exponent = 1 / np.sqrt((1/z[lo:, None])**2+(1/z[None, lo:hi])**2)
        block = g(radius,exponent)
        block *= scale[lo:,None]
        block *= scale[None,lo:hi]
        a[lo:,lo:hi] = block
    np.fill_diagonal(a, 1.)
    b = g(cdist(x, s), z[:, None]) * scale[:, None]
    # A single optimized Cholesky/triangular solve handles every RHS.
    assembled = perf_counter()
    lower = linalg.cholesky(a, lower=True, check_finite=False, overwrite_a=True)
    factored = perf_counter()
    y = linalg.solve_triangular(lower, b, lower=True, check_finite=False)
    potential = -(14.3996454784255 * (surface["dielectric"]-1.) /
                  (surface["dielectric"]+surface["offset"])) * (y.T @ y)
    projected = perf_counter()
    prep = projected - t + surface["surface_seconds"]
    try:
        import resource
        peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=="darwin" else 1024)
    except ImportError:
        peak_rss_bytes = None
    qs = np.asarray(surface["charges"])
    energies, phis, online = [], [], []
    start = perf_counter()
    for q in qs:
        phi = potential @ q
        energies.append(float(.5 * (q @ phi)))
        phis.append(phi)
        online.append(perf_counter()-start)
    return dict(method="dense-blas", space="CPU/SciPy", prep_s=prep, active_points=n,
                factor_bytes=a.nbytes, factor_shares_storage=bool(np.shares_memory(a,lower)),
                process_peak_rss_bytes=peak_rss_bytes, surface_s=surface["surface_seconds"],
                assembly_s=assembled-t, factor_s=factored-assembled, contraction_s=projected-factored,
                online_cumulative_s=online, energy_eV=energies,
                potentials=[p.tolist() for p in phis], width_eV=[0.]*len(qs))


def validate(runs, args):
    ref = runs["dense-blas" if args.matrix_scan else "direct"]
    for name, r in runs.items():
        times = r["online_cumulative_s"]
        if not (len(times) == args.queries and all(math.isfinite(t) and t > 0 for t in times)
                and all(b >= a for a,b in zip(times,times[1:]))
                and math.isfinite(r["prep_s"]) and r["prep_s"] >= 0):
            raise ValueError(f"{name}: timers or number of queries invalid")
        max_de, max_dp = 0., 0.
        for j, e in enumerate(r["energy_eV"]):
            er = ref["energy_eV"][j]
            if not math.isfinite(e): raise ValueError(f"non-finite {name} energy")
            max_de = max(max_de, abs(e-er))
            if name in ("family", "budget"):
                width = r["width_eV"][j]
                if not (0 <= width <= args.width*(1.+1e-9) and e-width-1e-8 <= er <= e+1e-8):
                    raise ValueError(f"{name}: independent energy outside interval at query {j}")
            elif abs(e-er) > 1e-8:
                raise ValueError(f"{name}: independent energy mismatch at query {j}")
            if name != "budget":
                a, b = r["potentials"][j], ref["potentials"][j]
                if len(a) != args.sources: raise ValueError("potential shape mismatch")
                for k,(x,y) in enumerate(zip(a,b)):
                    bound = r["potential_bounds"][j][k] if name=="family" else 0.
                    if not (math.isfinite(bound) and bound >= 0 and abs(x-y)<=bound+1e-8):
                        raise ValueError(f"{name}: source potential[{k}] misses its bound")
                    max_dp = max(max_dp,abs(x-y))
        r["max_delta_from_ref_eV"] = max_de
        r["max_potential_delta_eV_per_e"] = max_dp if name!="budget" else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--space",choices=("Cuda","OpenMP","Serial"),required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--waters",type=int,default=1)
    p.add_argument("--sources",type=int,default=12)
    p.add_argument("--queries",type=int,default=32)
    p.add_argument("--samples",type=int,default=3)
    p.add_argument("--width",type=float,default=1e-5,help="unit-charge-sphere energy width in eV")
    p.add_argument("--families",nargs="+",choices=("compact","spread"),default=["compact","spread"])
    p.add_argument("--matrix-scan",action="store_true",help="time only the prepared family and dense CPU BLAS; compare every query against the latter")
    p.add_argument("--dense-blas",action="store_true",help="include optimized, cached CPU dense response")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if min(args.threads,args.waters,args.sources,args.queries,args.samples)<1 or not (args.width>0):
        p.error("positive counts and width required")
    if args.matrix_scan and not args.dense_blas: p.error("--matrix-scan requires --dense-blas")
    if args.dense_blas:
        # Apply before loading NumPy. No assumptions on the user's default
        # BLAS threading; use the same configured count as the host solve.
        for env in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
            os.environ[env]=str(args.threads)
    methods=["family"] if args.matrix_scan else ["family","columns","direct","budget"]
    if args.dense_blas: methods.append("dense-blas")
    prefixes=sorted({1,args.queries,*[k for k in (8,32,64,128) if k<=args.queries]})
    report=dict(waters=args.waters,sources=args.sources,queries=args.queries,
                unit_charge_norm=1.,target_width_eV=args.width,space=args.space,threads=args.threads,
                samples=args.samples,prefixes=prefixes,reference=("dense-blas" if args.matrix_scan else "direct"),cases=[])
    for family in args.families:
        records=[]
        def get(which):
            cmd=[str(args.binary.resolve()),"--bench",which,str(args.waters),str(args.sources),
                 str(args.queries),str(args.threads),str(args.width),family]
            if args.matrix_scan: cmd.append("--matrix-scan")
            proc=subprocess.run(cmd,check=True,text=True,stdout=subprocess.PIPE)
            return json.loads(next(s for s in proc.stdout.splitlines() if s.startswith("{")))
        for k in range(args.samples):
            order=methods[k%len(methods):]+methods[:k%len(methods)]
            run={}
            for meth in order:
                if meth=="dense-blas":
                    # Isolated worker: the operating system peak includes SciPy/BLAS,
                    # but not high-water marks left by a previous sample.
                    surf=get("surface")
                    worker=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--dense-worker"],
                                          input=json.dumps(surf),text=True,capture_output=True)
                    if worker.returncode: raise RuntimeError("dense worker failed: "+worker.stderr)
                    run[meth]=json.loads(worker.stdout)
                else:
                    r=get(meth)
                    if (r["space"]!=args.space or r["method"]!=meth or
                        (args.space=="OpenMP" and r["host_threads"]!=args.threads)):
                        raise ValueError(f"wrong execution space or method: {r}")
                    run[meth]=r
            validate(run,args)
            records.append(run)
        info={}
        for meth in methods:
            rows=[r[meth] for r in records]
            info[meth]=dict(median_prep_s=median(r["prep_s"] for r in rows),
                    median_build_plus_prefix_s={str(k):median(r["prep_s"]+r["online_cumulative_s"][k-1] for r in rows)
                                                for k in prefixes},
                    max_energy_difference_eV=max(r["max_delta_from_ref_eV"] for r in rows),
                    max_potential_difference_eV_per_e=(None if meth=="budget" else
                              max(r["max_potential_delta_eV_per_e"] for r in rows)))
            if rows[0].get("process_peak_rss_bytes"):
                info[meth]["median_process_peak_rss_bytes"]=median(r["process_peak_rss_bytes"] for r in rows)
            if meth=="dense-blas":
                for field in ("surface_s","assembly_s","factor_s","contraction_s"):
                    info[meth]["median_"+field]=median(r[field] for r in rows)
        # Keep raw individual measured cumulative times, not redundant arrays
        # of repeated observables; exact seeds are in the driver.
        fields=("space","prep_s","online_cumulative_s","rank","passes","max_width_eV",
                "max_delta_from_ref_eV","max_potential_delta_eV_per_e","active_points","factor_bytes",
                "process_peak_rss_bytes","surface_s","assembly_s","factor_s","contraction_s","factor_shares_storage")
        compact=[{m:{k:v for k,v in row.items() if k in fields} for m,row in sample.items()} for sample in records]
        case=dict(family=family,rank=records[0]["family"]["rank"],pair_passes=records[0]["family"]["passes"],
                  uniform_width_eV=records[0]["family"]["max_width_eV"],summary=info,runs=compact)
        report["cases"].append(case)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(family,"rank",case["rank"],"total seconds at",prefixes,flush=True)
        for m in methods:print(m,info[m]["median_build_plus_prefix_s"],flush=True)
if __name__=="__main__":
    if sys.argv[1:]==["--dense-worker"]:
        print(json.dumps(dense_blas(json.load(sys.stdin)),allow_nan=False))
    else:
        main()
