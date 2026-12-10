#!/usr/bin/env python3
"""Time one-thread RHF/6-31G(d) with independent gas and solution SCFs.

Each repetition starts a fresh molecule/SCF/solvent. Timing is in-process,
from RHF creation through SCF convergence, not Python import or process launch.
"""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, scf, lib
from pyscf.data import radii
from pyscf.solvent import pcm
from pyscf.dft import gen_grid
from scipy.linalg import cho_factor, cho_solve

WATER = [('O',(0.,0.,0.)), ('H',(.75716,0.,.58626)), ('H',(-.75716,0.,.58626))]
SYSTEMS = {'water': (WATER,0), 'formaldehyde': ([('C',(0,0,0)),('O',(0,0,1.210)),
            ('H',(.938,0,-.592)),('H',(-.938,0,-.592))],0), 'fluoride': ([('F',(0,0,0))],-1),
            'water4': ([(s,(x+4*i,y,z)) for i in range(4) for s,(x,y,z) in WATER],0)}
RADII = {'H':1.20, 'C':1.70, 'O':1.52, 'F':1.47}
EPS = 78.3553


def configure(sol, epsilon=EPS):
    table = pcm.modified_Bondi.copy()
    for symbol, radius in RADII.items():
        table[gto.charge(symbol)] = radius / radii.BOHR
    sol.method = 'C-PCM'
    sol.eps = epsilon
    sol.vdw_scale, sol.r_probe = 1., 0.
    sol.radii_table, sol.lebedev_order = table, 29
    return sol


class CachedCholesky(pcm.PCM):
    """Strong non-stock baseline: factor the C-PCM S layer once, no D or R."""
    def build(self, ng=None):
        ng = gen_grid.LEBEDEV_ORDER[self.lebedev_order] if ng is None else ng
        self.surface = pcm.gen_surface(self.mol, ng=ng, rad=self.radii_table,
                                       surface_discretization_method='SWIG')
        _, S = pcm.get_D_S(self.surface, with_S=True, with_D=False)
        self.factor = cho_factor(S, lower=True, check_finite=False)
        probes = gto.fakemol_for_charges(self.surface['grid_coords'], expnt=self.surface['charge_exp']**2)
        nuclei = gto.fakemol_for_charges(self.mol.atom_coords())
        self.v_grids_n = self.mol.atom_charges() @ gto.mole.intor_cross(
            self.mol._add_suffix('int2c2e'), nuclei, probes)
        self._intermediates = {'ready':True}
        if getattr(self,'use_ao_cache',False):
            from solventkernals.pyscf_surface import FixedGeometryAO
            self.ao_cache = FixedGeometryAO(self.mol,self.surface,64)
            if self.ao_cache.integrals is not None:
                self._get_v = self.ao_cache.electronic_potential
                self._get_vmat = self.ao_cache.reaction_matrix

    def _get_vind(self, dm):
        if not self._intermediates: self.build()
        v = self.v_grids_n - self._get_v(dm.reshape(1,*dm.shape))[0]
        q = self._respond(v)
        self._intermediates.update(q_sym=q, v_grids=v)
        return .5*np.dot(v,q), self._get_vmat(q)[0]

    def _respond(self,v):
        return cho_solve(self.factor, -(1.-1./self.eps)*v, check_finite=False)


def calculation(case, method, repeat, archive=None, history_size=6, epsilon=EPS):
    xyz, charge = SYSTEMS[case]
    mol = gto.M(atom=xyz, charge=charge, basis='6-31g*', spin=0, cart=False,
                unit='Angstrom', symmetry=False, verbose=0)
    ticks = []
    start = time.perf_counter()
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-11, 1e-7, 100
    mf.chkfile = None
    if method != 'gas':
        if method in ('sk','sk-ao'):
            from solventkernals.pyscf_surface import SurfaceCPCM
            sol = SurfaceCPCM(mol, history_size=history_size, ao_cache_mib=64 if method=='sk-ao' else 0)
        else:
            sol = (pcm.PCM if method == 'native' else CachedCholesky)(mol)
            sol.use_ao_cache = (method == 'cholesky-ao')
        configure(sol, epsilon)
        orig = sol._get_vind
        def timed(dm):
            t = time.perf_counter(); ret = orig(dm)
            row = {'pcm_s':time.perf_counter()-t}
            if method in ('sk','sk-ao'):
                row.update(cg_steps=sol.last_response.iterations,
                           relative_residual=sol.last_response.relative_residual)
            ticks.append(row)
            return ret
        sol._get_vind = timed
        mf = pcm.pcm_for_scf(mf, sol)
    E = float(mf.kernel())
    wall = time.perf_counter()-start
    if not mf.converged: raise RuntimeError(f'{case}/{method} did not converge')
    row = dict(system=case, method=method, repetition=repeat, nao=mol.nao, cycles=int(mf.cycles),
               energy_Ha=E, wall_s=wall, converged=bool(mf.converged),
               pcm_total_s=sum(x['pcm_s'] for x in ticks), pcm_calls=ticks)
    if method != 'gas':
        q, v = sol._intermediates['q_sym'], sol._intermediates['v_grids']
        row.update(active_points=len(q), polarization_Ha=float(sol.e), charge_e=float(np.sum(q)))
        if method.endswith('-ao'):
            buf = sol._ao if method=='sk-ao' else sol.ao_cache
            row['ao_cache_bytes'] = 0 if buf.integrals is None else int(buf.integrals.nbytes)
    if archive is not None:
        data = dict(dm=mf.make_rdm1())
        if method != 'gas': data.update(q=q,v=v,ao_reaction=sol.v,centers=sol.surface['grid_coords'])
        np.savez_compressed(archive/f'{case}-{method}.npz', **data)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases', nargs='+', choices=SYSTEMS, default=list(SYSTEMS))
    ap.add_argument('--methods', nargs='+', choices=['gas','native','sk','cholesky','sk-ao','cholesky-ao'],
                    default=['gas','native','sk','cholesky'])
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--history-size', type=int, default=6)
    ap.add_argument('--epsilon', type=float, default=EPS)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--archive', type=Path, help='Save final densities, charges and reaction AO matrix')
    args = ap.parse_args()
    if args.reps<1: ap.error('--reps must be positive')
    if args.archive: args.archive.mkdir(parents=True,exist_ok=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    lib.num_threads(1)
    # Resolve extension imports before starting any timing.
    if any(m.startswith('sk') or m.endswith('-ao') for m in args.methods):
        from solventkernals.pyscf_surface import SurfaceCPCM
    from threadpoolctl import threadpool_info, threadpool_limits
    from importlib.metadata import version
    with threadpool_limits(limits=1):
        out = dict(os=platform.system(), os_release=platform.release(), machine=platform.machine(),
                   python=platform.python_version(), pyscf=pyscf.__version__, numpy=np.__version__,
                   scipy=version('scipy'), threads=lib.num_threads(), threadpools=[{k:v for k,v in d.items() if k!="filepath"} for d in threadpool_info()],
                   basis='6-31G(d), spherical d', scf='RHF, no symmetry', eps=args.epsilon, dielectric_offset=0,
                   radii_A=RADII, xyz_A=SYSTEMS, ng=302, switch='SWIG', history_size=args.history_size,
                   timing='In-process: initialized Python; fresh SCF, including solvent setup, each repetition',
                   rows=[])
        for case in args.cases:
            for rep in range(args.reps):
                # rotate the first engine to avoid assigning warm-up to one solver throughout
                methods = args.methods[rep%len(args.methods):]+args.methods[:rep%len(args.methods)]
                for method in methods:
                    row = calculation(case,method,rep+1,args.archive if rep==args.reps-1 else None,args.history_size,args.epsilon)
                    out['rows'].append(row)
                    print(case,method,rep+1,format(row['energy_Ha'],'.12f'),format(row['wall_s'],'.4f'),flush=True)
                    args.output.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': main()
