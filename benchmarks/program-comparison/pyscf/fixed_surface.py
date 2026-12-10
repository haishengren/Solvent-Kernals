#!/usr/bin/env python3
"""Fixed-surface test with real PySCF ground-state potentials and independent SCF densities.

Replays every native SCF potential, in order, through stock C-PCM's two
general solves, a cached LAPACK Cholesky factor, or SolventKernals. The
boundary timing includes each method's required boundary setup; it excludes
common cavity generation and AO contractions. Also reports q and AO-matrix
agreement and the reciprocal frozen-relaxation null control.
"""
from run import SYSTEMS, EPS, configure
import argparse
import json
import time
from pathlib import Path
import numpy as np
from pyscf import gto, scf, lib
from pyscf.data import radii
from pyscf.solvent import pcm
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits
from libsolvent import SurfaceCpcmPlan
from solventkernals.pyscf_surface import EV_PER_AU


def run_case(case, archive, reps):
    atoms, charge = SYSTEMS[case]
    mol = gto.M(atom=atoms, charge=charge, basis='6-31g*', spin=0,
                unit='Angstrom', symmetry=False, verbose=0)
    native = configure(pcm.PCM(mol))
    history = []
    old = native._get_vind
    def record(dm):
        r = old(dm)
        history.append(native._intermediates['v_grids'].copy())
        return r
    native._get_vind = record
    mf = pcm.pcm_for_scf(scf.RHF(mol),native)
    mf.conv_tol,mf.conv_tol_grad,mf.chkfile=1e-11,1e-7,None
    mf.kernel()
    if not mf.converged: raise RuntimeError('native trajectory not converged')
    surface = native.surface
    coords, widths, f = (surface[key] for key in ('grid_coords','charge_exp','switch_fun'))
    def sk_plan(recycle=6):
        return SurfaceCpcmPlan(coords*radii.BOHR,widths/radii.BOHR,f,EPS,recycle)
    def run_one(method):
        t0=time.perf_counter()
        if method=='native':
            _,S=pcm.get_D_S(surface,with_D=True)
            R=-(1.-1./EPS)*np.eye(len(coords))
        elif method=='cholesky':
            _,S=pcm.get_D_S(surface,with_D=False)
            L=cho_factor(S,lower=True,check_finite=False)
        else:
            plan=sk_plan(6 if method=='sk' else 0)
        t1=time.perf_counter()
        rows=[]
        for v in history:
            if method=='native':
                q=.5*(np.linalg.solve(S,R@v)+R.T@np.linalg.solve(S.T,v))
            elif method=='cholesky':
                q=cho_solve(L,-(1.-1./EPS)*v,check_finite=False)
            else:
                r=plan.apply(v*EV_PER_AU)
                q=np.asarray(r.charges_e)
                rows.append(r.iterations)
        t2=time.perf_counter()
        return dict(setup_s=t1-t0, trajectory_s=t2-t1, total_s=t2-t0,
                    charge_error_final_e=float(np.max(np.abs(q-native._intermediates['q_sym']))),
                    cg_steps=rows)
    modes=['native','sk','cholesky','sk-no-history']
    timings={k:[] for k in modes}
    for rep in range(reps):
        for k in modes[rep%len(modes):]+modes[:rep%len(modes)]:
            timings[k].append(run_one(k))
    arrays={k:dict(np.load(archive/f'{case}-{k}.npz')) for k in ('gas','native','sk','cholesky')}
    # A and B differ in the *electronic density* only: all nuclei and surface
    # coordinates are identical. Nuclear terms cancel in V_B - V_A.
    for k in ('sk','cholesky'):
        if not np.array_equal(arrays[k]['centers'],arrays['native']['centers']):
            raise RuntimeError(f'{case}: cavity mismatch in {k}')
    dA=arrays['gas']['dm']; dB=arrays['native']['dm']
    vA,vB=native.v_grids_n-native._get_v(np.stack([dA,dB]))
    p=sk_plan()
    def qr(v):
        r=p.apply(v*EV_PER_AU)
        return np.asarray(r.charges_e),r.polarization_eV/EV_PER_AU
    qA,eA=qr(vA);qB,eB=qr(vB)
    dv=vB-vA
    fwd=float(eA+qA@dv-eB)
    rev=float(eB-qB@dv-eA)
    expected=float(-.5*(qB-qA)@dv)
    result=dict(case=case, nodes=len(f), scf_rhs=len(history), traces=timings,
                solvent_charge_fixed_density_Linf_e=float(np.max(np.abs(qB-native._intermediates['q_sym']))),
                # qB is evaluated from the final saved density, which can differ minutely
                # from the last SCF evaluation. Also compare the independent direct solution at vB.
                charge_vs_direct_fixed_vB_Linf_e=float(np.max(np.abs(qB-np.linalg.solve(native._intermediates['S'],-(1.-1./EPS)*vB)))),
                converged_comparisons={k:{name:float(np.max(np.abs(arrays[k][name]-arrays['native'][name])))
                    for name in ('q','ao_reaction','dm','v')} for k in ('sk','cholesky')},
                density_pair='A=gas RHF; B=equilibrium native solvated RHF; fixed common SWIG surface',
                electron_number_difference=float(np.einsum('ij,ji->',dB-dA,mol.intor_symmetric('int1e_ovlp'))),
                rms_dV_Ha_e=float(np.sqrt(np.mean(dv**2))),max_dV_Ha_e=float(np.max(np.abs(dv))),
                A_frozen_at_B_relaxation_Ha=fwd,B_frozen_at_A_relaxation_Ha=rev,
                independent_quadratic_Ha=expected,directional_gap_Ha=fwd-rev)
    if min(fwd,rev)<-1e-11 or abs(fwd-rev)>1e-10 or abs(expected-fwd)>1e-10:
        raise RuntimeError('linear PCM directional null control failed')
    if result['charge_vs_direct_fixed_vB_Linf_e']>1e-9:
        raise RuntimeError('fixed-potential surface charges disagree with native LAPACK')
    for mode in timings:
        if max(r['charge_error_final_e'] for r in timings[mode])>1e-8:
            raise RuntimeError(f'boundary path disagrees: {mode}')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases',nargs='+',choices=SYSTEMS,default=list(SYSTEMS))
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--reps',type=int,default=3)
    a=ap.parse_args()
    lib.num_threads(1)
    out={'scope':'single-worker CPU, matched fixed surface, real SCF potential trajectory', 'cases':[]}
    with threadpool_limits(limits=1):
        for case in a.cases:
            row=run_case(case,a.archive,a.reps)
            out['cases'].append(row)
            print(case, row['directional_gap_Ha'], row['charge_vs_direct_fixed_vB_Linf_e'],flush=True)
            a.output.write_text(json.dumps(out,indent=2)+'\n')
