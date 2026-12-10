#!/usr/bin/env python3
"""Compare full FP64 cuSOLVER dense and certified matrix-free charge response.

Example after building benchmark_cosmo_dense_cuda.cu:
  python3 tools/benchmark_cosmo_dense_cuda.py --candidate "$B/SolventKernals_cosmo_response_family" \
      --dense ./dense_cuda --waters 1 4 8 16 --sources 12 --queries 8 --samples 3 --output v100.json

All preparation but first CUDA/library initialization is counted, including the
fixed-cavity construction exported by the library. Both prepared methods then
evaluate the requested small charge vectors on the host. The exact method
constructs and tensors the same Gaussian point-source operator on the GPU.
With 12 spread source channels, points are near at most the first 12 atoms;
increasing the number of waters enlarges the cavity, not the charge basis.
"""
import argparse
import array
import json
import math
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys


def record(cmd, stdin=None):
    p=subprocess.run(cmd,input=stdin,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError(" ".join(map(str,cmd)) + ": " + p.stderr.decode(errors="replace"))
    return json.loads(next(l for l in p.stdout.splitlines() if l.startswith(b"{")))


def pack(s):
    p=s["surface"]; w=s["sources"]; q=s["charges"]
    header=struct.pack("<4sIIIddd",b"CWR1",len(p),len(w),len(q),s["dielectric"],s["offset"],s["surface_seconds"])
    nums=array.array("d",(v for rows in (p,w,q) for row in rows for v in row))
    if sys.byteorder!="little":nums.byteswap()
    return header+nums.tobytes()


def compare(r,d,data,args):
    n=args.queries;m=args.sources;mx=mp=0.
    if not (len(d["energy_eV"])==len(r["energy_eV"])==n and len(d["potentials"])==len(r["potentials"])==n and
            d["active_points"]==r["active_points"]==len(data["surface"]) and
            r["space"]==d["space"]=="Cuda" and d["sources"]==m and
            d["factor_bytes"]==8*d["active_points"]**2 and 0<r["max_width_eV"]<=args.width):
        raise ValueError("data shape, device or certified tolerance mismatch")
    for j in range(n):
        e=d["energy_eV"][j];hi=r["energy_eV"][j];lo=hi-r["width_eV"][j]
        if not all(math.isfinite(x) for x in (e,hi,lo)) or not lo-1.e-10<=e<=hi+1.e-10:
            raise ValueError(f"independent GPU energy missed the family interval at query {j}: {lo}, {e}, {hi}")
        mx=max(mx,abs(e-hi))
        if len(d["potentials"][j])!=m or len(r["potential_bounds"][j])!=m:raise ValueError("potential dimension")
        for k in range(m):
            error=abs(d["potentials"][j][k]-r["potentials"][j][k])
            if not error<=r["potential_bounds"][j][k]+1.e-9: raise ValueError(f"missed mode potential at {j},{k}")
            mp=max(mp,error)
    return mx,mp


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",type=Path,required=True);p.add_argument("--dense",type=Path,required=True)
    p.add_argument("--waters",nargs="+",type=int,default=[1,4,8,16]);p.add_argument("--sources",type=int,default=12)
    p.add_argument("--queries",type=int,default=8);p.add_argument("--samples",type=int,default=3)
    p.add_argument("--width",type=float,default=1e-5);p.add_argument("--family",choices=["spread","compact"],default="spread")
    p.add_argument("--matrix-free-only",action="store_true",help="do not allocate a dense factor: compare one charge vector with an independent original-system solve")
    p.add_argument("--device-memory-mib",type=int,help="physical device memory from nvidia-smi; required in matrix-free-only mode")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if min([a.queries,a.sources,a.samples]+a.waters)<1 or not (a.width>0.):p.error("positive dimensions and width required")
    if a.matrix_free_only and (a.device_memory_mib is None or a.device_memory_mib<1):
        p.error("supply actual --device-memory-mib for the capacity comparison")
    report=dict(width_eV_for_unit_charge=a.width,queries=a.queries,family=a.family,sources=a.sources,
                samples=a.samples,backend="Cuda",cases=[])
    for waters in a.waters:
        def candidate(method,queries=a.queries):
            return record([str(a.candidate.resolve()),"--bench",method,str(waters),str(a.sources),str(queries),"1",
                           str(a.width),a.family,"--matrix-scan"])
        rows=[]
        if a.matrix_free_only:
            # Test a real solve instead of provoking an out-of-memory error.
            ref=candidate("direct",1); report["reference"]="strict matrix-free COSMO, first query only"
            for i in range(a.samples):
                r=candidate("family")
                n=r["active_points"]; factor_bytes=8*n*n
                capacity=a.device_memory_mib*1024**2
                if factor_bytes<=capacity: raise ValueError("the dense factor would fit the stated capacity")
                e=ref["energy_eV"][0];u=r["energy_eV"][0];width=r["width_eV"][0]
                if not (r["space"]==ref["space"]=="Cuda" and r["method"]=="family" and ref["method"]=="direct" and
                        len(r["online_cumulative_s"])==a.queries and 0<r["max_width_eV"]<=a.width and
                        0<=width<=a.width*(1+1e-9) and u-width-1e-9<=e<=u+1e-9 and r["prep_s"]>0):
                    raise ValueError("matrix-free-only energy verification failed")
                phi=ref["potentials"][0]
                if not (len(phi)==len(r["potentials"][0])==len(r["potential_bounds"][0])==a.sources):raise ValueError("strict potential shape")
                errors=[abs(x-y) for x,y in zip(phi,r["potentials"][0])]
                if not all(x<=b+1e-9 for x,b in zip(errors,r["potential_bounds"][0])):raise ValueError("strict potentials outside certificate")
                rows.append(dict(family={k:v for k,v in r.items() if k not in ("potentials","potential_bounds")},
                                 first_query=dict(energy_ref_eV=e,upper_delta_eV=u-e,width_eV=width,
                                                  strict_potential_eV_per_e=phi,
                                                  potential_error_eV_per_e=errors,potential_bound_eV_per_e=r["potential_bounds"][0])))
            case=dict(waters=waters,active_points=n,factor_bytes=factor_bytes,device_capacity_bytes=capacity,
                      median_total_family_s=median(s["family"]["prep_s"]+s["family"]["online_cumulative_s"][-1] for s in rows),
                      first_strict_query_s=ref["online_cumulative_s"][0],samples=rows)
            report["cases"].append(case)
            a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
            print(f"{waters} waters, {n} active: family={case['median_total_family_s']:.5f}s; dense factor {factor_bytes} B exceeds {capacity} B; verified against strict matrix-free solve.",flush=True)
            continue
        for i in range(a.samples):
            order=["family","dense-cuda"] if i%2==0 else ["dense-cuda","family"]
            x={};surf=None
            for method in order:
                if method=="dense-cuda":
                    surf=candidate("surface")
                    x[method]=record([str(a.dense.resolve())],pack(surf))
                else: x[method]=candidate("family")
            assert surf is not None
            r=x["family"];d=x["dense-cuda"];de,dp=compare(r,d,surf,a)
            # Additional independent original-system residual reference on one water;
            # its time is never included in the comparison.
            if waters==1 and i==0:
                check=candidate("direct")
                energy=max(abs(v-z) for v,z in zip(d["energy_eV"],check["energy_eV"]))
                phi=max(abs(v-z) for l,s in zip(d["potentials"],check["potentials"]) for v,z in zip(l,s))
                if energy>1e-8 or phi>1e-8:raise ValueError("cuSOLVER tensor differs from original-surface strict solve")
                report["one_water_check"]={"max_dense_vs_strict_eV":energy,"max_dense_vs_strict_eV_per_e":phi}
            for r in x.values():
                if not (r["prep_s"]>0 and len(r["online_cumulative_s"])==a.queries
                        and 0<r["online_cumulative_s"][0]<=r["online_cumulative_s"][-1]):raise ValueError("invalid timers")
            # Include the two GPU builds' actual values for every queried energy.
            # Large public/surplus charge tensors are not required to reproduce them.
            rows.append(dict(order=order,max_upper_energy_difference_eV=de,max_potential_difference_eV_per_e=dp,
                    family={k:v for k,v in x["family"].items() if k!="potential_bounds" and k!="potentials"},
                    dense={k:v for k,v in x["dense-cuda"].items() if k!="potentials"}))
        median_total=lambda name:median(r[name]["prep_s"]+r[name]["online_cumulative_s"][-1] for r in rows)
        case=dict(waters=waters,active_points=rows[0]["dense"]["active_points"],
                  median_total_family_s=median_total("family"),median_total_dense_s=median_total("dense"),
                  median_dense_factor_s=median(r["dense"]["factor_s"] for r in rows),
                  factor_bytes=rows[0]["dense"]["factor_bytes"],samples=rows)
        report["cases"].append(case)
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(f'{waters} waters, {case["active_points"]} active: family={case["median_total_family_s"]:.5f}s '
              f'dense-cuda={case["median_total_dense_s"]:.5f}s factor={case["median_dense_factor_s"]:.5f}s',flush=True)
if __name__=="__main__":main()
