#!/usr/bin/env python3
"""Archive two real SCF surface fields per molecule for direct independent checks."""
from run import SYSTEMS, configure
import argparse
from pathlib import Path
import numpy as np
from pyscf import gto
from pyscf.solvent import pcm
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    fields={}
    with threadpool_limits(limits=1):
        for case,(atoms,charge) in SYSTEMS.items():
            mol=gto.M(atom=atoms,charge=charge,basis='6-31g*',spin=0,unit='Angstrom',verbose=0)
            engine=configure(pcm.PCM(mol)); engine.build()
            densities=np.array([np.load(a.archive/f'{case}-{m}.npz')['dm'] for m in ('gas','native')])
            v=engine.v_grids_n-engine._get_v(densities)
            factor=cho_factor(engine._intermediates['S'],lower=True)
            q=cho_solve(factor,-(1.-1./engine.eps)*v.T).T
            data={'xyz_bohr':engine.surface['grid_coords'],'zeta_per_bohr':engine.surface['charge_exp'],
                  'F':engine.surface['switch_fun'],'Vgas_Eh_per_e':v[0],'Vliq_Eh_per_e':v[1],
                  'qgas_e':q[0],'qliq_e':q[1]}
            fields.update({case+'__'+k:x for k,x in data.items()})
    np.savez_compressed(a.output,**fields)
