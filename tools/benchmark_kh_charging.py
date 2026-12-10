#!/usr/bin/env python3
"""Measure the bounded 17-point charging scan and independent nonlinear controls."""
import argparse
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--binary', type=Path, required=True)
p.add_argument('--tip3p', type=Path, required=True)
p.add_argument('--spc', type=Path, required=True)
p.add_argument('--samples', type=int, default=3)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.samples < 1:
    p.error('at least one measured sample is required')
env = dict(os.environ, OMP_NUM_THREADS='1', OMP_PROC_BIND='close')
cases = []
for water, n, dq in [('tip3p', 16, .05), ('tip3p', 16, .10), ('tip3p', 16, .20),
                     ('tip3p', 16, -.10), ('tip3p', 24, .10), ('spc', 16, .10)]:
    samples = []
    for rep in range(args.samples + 1):
        text = subprocess.check_output([str(args.binary.resolve()), water, str(getattr(args, water)),
                                       str(n), str(dq), '0.0001'], text=True, env=env)
        header, *points = [line.split(',') for line in text.splitlines() if line.startswith(('case,','point,'))]
        _, _, _, _, _, anchors, path, cold, fwd, rev, ow, hw, warm, discrepancy = header
        if not rep:
            continue
        points = [dict(zip(('fraction','lower_eV','full_OZ_eV','upper_eV'),map(float,row[1:]))) for row in points]
        # Endpoint energies and exact endpoint slopes give an inexpensive, unbounded cubic.
        ea, eb = points[0]['full_OZ_eV'], points[-1]['full_OZ_eV']
        m0, m1 = float(fwd) + eb - ea, eb - ea - float(rev)
        for row in points:
            t = row['fraction']
            row['endpoint_hermite_eV'] = (1+2*t)*(1-t)**2*ea + t*(1-t)**2*m0 + t*t*(3-2*t)*eb - (1-t)*t*t*m1
        samples.append(dict(path_s=float(path),cold_s=float(cold),warm_s=float(warm),warm_error_eV=float(discrepancy)))
    median = {k: statistics.median(sample[k] for sample in samples) for k in ('path_s','cold_s','warm_s')}
    cases.append(dict(water=water, grid=n, dq_e=dq, anchor_count=int(anchors), forward_eV=float(fwd), reverse_eV=float(rev),
                      site_difference_eV={'O':float(ow),'H':float(hw)}, samples=samples, median=median, points=points))
    print(water,n,dq,anchors,median,flush=True)
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(dict(system=platform.system(),architecture=platform.machine(),width_eV=1e-4,
    points=17,thread_count=1,discarded_repetitions=1,cases=cases),indent=2)+'\n')
