#!/usr/bin/env python3
"""Measure PySCF as an external command, for the Q-Chem single-core comparison."""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

SYSTEMS = ('water', 'formaldehyde', 'fluoride', 'water4')
METHODS = ('gas', 'native', 'sk', 'cholesky', 'sk-ao', 'cholesky-ao')
DEFAULT_METHODS = ('gas', 'native', 'sk-ao', 'cholesky-ao')
DEFAULT_DRIVER = Path(__file__).resolve().parents[1] / 'benchmarks/program-comparison/pyscf/run.py'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runner', type=Path, default=DEFAULT_DRIVER, help='PySCF SCF benchmark driver')
    ap.add_argument('--workdir', required=True, type=Path, help='New output directory')
    ap.add_argument('--cpu', required=True, type=int)
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=DEFAULT_METHODS)
    ap.add_argument('--repeats', default=3, type=int)
    args = ap.parse_args()
    if args.repeats < 3 or args.cpu not in os.sched_getaffinity(0):
        ap.error('Choose an available logical CPU and at least 3 repeats')
    root, runner = args.workdir.absolute(), args.runner.resolve(strict=True)
    root.mkdir(parents=True, exist_ok=False)
    rows, summary = [], {}
    workloads = [(s, m) for s in SYSTEMS for m in args.methods]
    for rep in range(args.repeats + 1):
        order = workloads[rep % len(workloads):] + workloads[:rep % len(workloads)]
        for s, m in (reversed(order) if rep % 2 else order):
            fn = root / f'{s}.{m}.{rep}.json'
            cmd = ['taskset', '-c', str(args.cpu), sys.executable, str(runner), '--cases', s, '--methods', m,
                   '--reps', '1', '--output', str(fn)]
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True, cwd=root, stdout=subprocess.DEVNULL)
            wall = time.perf_counter() - t0
            d = json.loads(fn.read_text())
            [r] = d['rows']
            if (not r['converged'] or d['threads'] != 1 or r['method'] != m or r['system'] != s
                    or any(t['num_threads'] != 1 for t in d['threadpools'])):
                raise ValueError('Incorrect workload, convergence or thread count: ' + str(fn))
            rows.append(dict(system=s, method=m, repeat=rep, warmup=rep == 0, external_wall_s=wall,
                             scf_wall_s=r['wall_s'], pcm_total_s=r['pcm_total_s'], energy_Ha=r['energy_Ha'],
                             cycles=r['cycles'], active_points=r.get('active_points'),
                             polarization_Ha=r.get('polarization_Ha'), charge_e=r.get('charge_e'),
                             ao_cache_bytes=r.get('ao_cache_bytes'), pcm_calls=r['pcm_calls']))
            print(f'{s}.{m} rep {rep}: external {wall:.4f} s; SCF {r["wall_s"]:.4f} s', flush=True)
    for s, m in workloads:
        group = [r for r in rows if not r['warmup'] and r['system'] == s and r['method'] == m]
        summary[f'{s}.{m}'] = {}
        for metric in ['external_wall_s', 'scf_wall_s', 'pcm_total_s', 'energy_Ha']:
            v = [r[metric] for r in group]
            summary[f'{s}.{m}'][metric] = dict(median=statistics.median(v), min=min(v), max=max(v))
    result = dict(cpu_affinity=[args.cpu], python=platform.python_version(), pyscf=d['pyscf'],
                  numpy=d['numpy'], scipy=d['scipy'], threads=d['threads'], repeats=args.repeats, warmups=1,
                  timing='New Python invocation per calculation, including imports, driver setup, SCF and output',
                  threadpools=d['threadpools'], summary=summary, rows=rows)
    (root / 'results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
