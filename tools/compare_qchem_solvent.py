#!/usr/bin/env python3
"""Benchmark independent Q-Chem RHF gas/C-PCM jobs on one CPU core."""
import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

WATER = [('O', 0, 0, 0), ('H', .75716, 0, .58626), ('H', -.75716, 0, .58626)]
MOLECULES = {
    'water': (0, WATER),
    'formaldehyde': (0, [('C', 0, 0, 0), ('O', 0, 0, 1.210),
                          ('H', .938, 0, -.592), ('H', -.938, 0, -.592)]),
    'fluoride': (-1, [('F', 0, 0, 0)]),
    'water4': (0, [(el, x + 4.0 * i, y, z) for i in range(4) for el, x, y, z in WATER]),
}
ELEMENTS = {'H': (1, 1.20, 2), 'C': (6, 1.70, 14), 'O': (8, 1.52, 14), 'F': (9, 1.47, 14)}
EPS = {'gas': None, 'water': 78.3553, 'low_eps': 1.776}
NUM = r'([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)'
HARTREE_TO_KCAL_MOL = 627.5094740631


def cases():
    return [(species, medium) for species in MOLECULES for medium in ('gas', 'water')] + [
        ('fluoride', 'low_eps'), ('water', 'low_eps')]


def input_text(species, medium):
    charge, atoms = MOLECULES[species]
    geo = '\n'.join(f'{el} {x: .8f} {y: .8f} {z: .8f}' for el, x, y, z in atoms)
    txt = (f'$molecule\n{charge} 1\n{geo}\n$end\n\n'
           '$rem\n JOBTYPE SP\n METHOD HF\n BASIS 6-31G(d)\n PURECART 1111\n'
           ' SCF_CONVERGENCE 10\n THRESH 14\n SYMMETRY FALSE\n SYM_IGNORE TRUE\n')
    if EPS[medium] is None:
        return txt + '$end\n'
    radii = sorted({ELEMENTS[el][:2] for el, _, _, _ in atoms})
    vdw = '\n'.join(f'{z} {r:.3f}' for z, r in radii)
    return (txt + ' SOLVENT_METHOD PCM\n$end\n\n'
            '$pcm\n Theory CPCM\n Method SWIG\n Solver Inversion\n'
            ' HeavyPoints 302\n HPoints 302\n Radii Read\n VdwScale 1.0\n'
            ' SASradius 0.0\n SwitchThresh 16\n$end\n\n'
            f'$solvent\n Dielectric {EPS[medium]}\n$end\n\n$van_der_waals\n1\n{vdw}\n$end\n')


def matched(pattern, text):
    result = re.search(pattern, text, re.MULTILINE)
    if not result:
        raise ValueError(f'No match in Q-Chem output: {pattern}')
    return result.groups()


def scalar(pattern, text):
    return float(matched(pattern, text)[0])


def parse_output(species, medium, output):
    if 'Thank you very much for using Q-Chem' not in output:
        raise ValueError('Missing Q-Chem normal termination')
    nl = r'[ \t]+'
    scf = matched(r'^\s*(\d+)' + nl + NUM + nl + NUM + nl + r'Convergence criterion met', output)
    job = matched('Total job time:\\s*' + NUM + r's\(wall\),\s*' + NUM + r's\(cpu\)', output)
    scf_time = matched(r'SCF time:\s*CPU\s*' + NUM + r's\s+wall\s*' + NUM + 's', output)
    final_energy = float(scf[1])
    summary_energy = scalar(r'^ Total energy\s*=\s*' + NUM, output)
    if abs(final_energy - summary_energy) > 1e-8:
        raise ValueError('Last SCF iterate and final printed total disagree')
    threads = int(matched(r'Number of threads\s*=\s*(\d+)', output)[0])
    basis = int(matched(r'There are \d+ shells and (\d+) basis functions', output)[0])
    charge, atoms = MOLECULES[species]
    ne = sum(ELEMENTS[el][0] for el, _, _, _ in atoms) - charge
    spin_pop = matched(r'There are\s+(\d+) alpha and\s+(\d+) beta electrons', output)
    if (threads != 1 or basis != sum(ELEMENTS[el][2] for el, _, _, _ in atoms)
            or tuple(map(int, spin_pop)) != (ne // 2, ne // 2)):
        raise ValueError(f'Unexpected thread count, basis size or electron count: {threads}, {basis}, {spin_pop}')
    result = dict(version=matched(r'^ (Q-Chem [\d.]+ for [^\n]+)', output)[0],
                  threads=threads, basis_functions=basis, scf_cycles=int(scf[0]), diis_residual=float(scf[2]),
                  total_hartree=final_energy, total_printed_hartree=summary_energy,
                  job_wall_s=float(job[0]), job_cpu_s=float(job[1]),
                  scf_cpu_s=float(scf_time[0]), scf_wall_s=float(scf_time[1]))
    if EPS[medium] is None:
        if 'Final PCM Free Energy Summary' in output:
            raise ValueError('PCM appeared in the gas reference')
        return result
    factor = scalar(r'Using C-PCM dielectric factor.*\(eps-1\)/eps\s*=\s*' + NUM, output)
    if abs(factor - (1 - 1 / EPS[medium])) > 5.1e-7:
        raise ValueError('Mismatched C-PCM scaling')
    actual_radii = [(int(z), float(r)) for z, r in re.findall(r'Atom\s+\d+\s+Z\s*=\s*(\d+)\s+R\s*=\s*' + NUM, output)]
    if actual_radii != [ELEMENTS[el][:2] for el, _, _, _ in atoms]:
        raise ValueError('Unexpected final PCM radii')
    for phrase in ('Using 302 Lebedev grid points for each H atom',
                   'Using 302 Lebedev grid points for other atoms', 'Using smooth SwiG surface discretization'):
        if phrase not in output:
            raise ValueError('Incorrect cavity: missing ' + phrase)
    keep, discard = map(int, matched(r'Keep (\d+) surface tesserae and discard (\d+) interior', output))
    cutoff = scalar('Remove points where switching function is < ' + NUM, output)
    if cutoff != 1e-16 or keep + discard != 302 * len(atoms):
        raise ValueError('Incorrect cavity cutoff or number of starting points')
    polar = scalar(r'G_electrostatic\s*=\s*' + NUM, output)
    internal = scalar(r'Solute Internal Energy \(H0\)\s*=\s*' + NUM, output)
    nonel = scalar(r'Non-electrostatic Free Energy\s*=\s*' + NUM, output)
    if nonel != 0 or abs(internal + polar - final_energy) > 1.1e-8:
        raise ValueError('Printed PCM free-energy components do not sum correctly')
    result.update(tesserae=keep, discarded=discard, switching_cutoff=cutoff,
                  area_angstrom2=scalar('Molecular Surface Area = ' + NUM, output),
                  dielectric_factor_printed=factor, polar_hartree=polar,
                  solute_internal_hartree=internal, nonelectrostatic_hartree=nonel)
    return result


def srange(values):
    return {k: fn(values) for k, fn in [('median', statistics.median), ('min', min), ('max', max)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', required=True, type=Path, help='New directory for inputs, launcher and raw outputs')
    parser.add_argument('--write-inputs-only', action='store_true')
    parser.add_argument('--repeats', type=int, default=5, help='Measured independent jobs per case, following one warm-up')
    parser.add_argument('--cpu', type=int, help='Linux CPU number for single-CPU affinity; defaults to first allowed CPU')
    parser.add_argument('--qchem', default='qchem')
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error('--repeats must be at least 3')
    root = args.workdir.absolute()
    root.mkdir(parents=True, exist_ok=False)
    inputs = root / 'inputs'
    inputs.mkdir()
    workloads = cases()
    for species, medium in workloads:
        (inputs / f'{species}.{medium}.in').write_text(input_text(species, medium))
    if args.write_inputs_only:
        return
    exe = shutil.which(args.qchem)
    if not exe or not shutil.which('taskset'):
        parser.error('A licensed Q-Chem executable and Linux taskset are required')
    cpu = min(os.sched_getaffinity(0)) if args.cpu is None else args.cpu
    if cpu not in os.sched_getaffinity(0):
        parser.error(f'CPU {cpu} is unavailable')
    scratch = root / 'scratch'
    scratch.mkdir()
    env = {**os.environ, 'QCSCRATCH': str(scratch), 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1'}
    machine = dict(cpu_model=matched(r'^model name\s*:\s*(.*)', Path('/proc/cpuinfo').read_text())[0],
                   cpu_affinity=[cpu], cpus_online=os.cpu_count(), kernel=platform.release(),
                   python=platform.python_version())
    rows = []
    for rep in range(args.repeats + 1):
        # Keep measured workloads serial; rotate the first case and alternate the sweep direction.
        order = workloads[rep % len(workloads):] + workloads[:rep % len(workloads)]
        for species, medium in (reversed(order) if rep % 2 else order):
            case = f'{species}.{medium}'
            trial = root / ('warmup' if rep == 0 else f'rep{rep:02}') / case
            trial.mkdir(parents=True)
            inp = inputs / (case + '.in')
            out = trial / 'qchem.out'
            with (trial / 'launcher.log').open('w') as launcher:
                tic = time.perf_counter()
                proc = subprocess.run(['taskset', '-c', str(cpu), exe, '-nt', '1', str(inp), str(out)],
                                      cwd=trial, env=env, stdout=launcher, stderr=subprocess.STDOUT)
                wall = time.perf_counter() - tic
            if proc.returncode:
                raise RuntimeError(f'Q-Chem returned {proc.returncode}; see {trial}')
            try:
                result = parse_output(species, medium, out.read_text(errors='replace'))
            except ValueError as exc:
                raise ValueError(f'{trial}: {exc}') from exc
            print(f'{rep} {case}: {result["total_hartree"]} Eh, {wall:.3f} s', flush=True)
            rows.append(dict(system=species, medium=medium, repeat=rep, warmup=(rep == 0),
                             external_wall_s=wall, **result))
            (root / 'trials.json').write_text(json.dumps(rows, indent=2) + '\n')
    summary = {}
    for species, medium in workloads:
        rs = [r for r in rows if not r['warmup'] and r['system'] == species and r['medium'] == medium]
        metrics = ['external_wall_s', 'job_wall_s', 'job_cpu_s', 'scf_cpu_s', 'scf_wall_s', 'total_hartree']
        if EPS[medium] is not None:
            metrics += ['polar_hartree', 'solute_internal_hartree', 'tesserae']
        summary[f'{species}.{medium}'] = {k: srange([r[k] for r in rs]) for k in metrics}
        if max(r['total_hartree'] for r in rs) - min(r['total_hartree'] for r in rs) > 1e-9:
            raise ValueError(f'Independent energies were not reproducible for {species}, {medium}')
        if medium != 'gas':
            entry = summary[f'{species}.{medium}']
            gas = summary[f'{species}.gas']['total_hartree']['median']
            delta = entry['total_hartree']['median'] - gas
            entry['delta_total_hartree'] = delta
            entry['delta_total_kcal_mol'] = delta * HARTREE_TO_KCAL_MOL
            entry['solute_relaxation_hartree'] = entry['solute_internal_hartree']['median'] - gas
    (root / 'results.json').write_text(json.dumps(dict(machine=machine, repeats=args.repeats, warmups=1,
                                               hartree_to_kcal_mol=HARTREE_TO_KCAL_MOL,
                                               summary=summary, trials=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
