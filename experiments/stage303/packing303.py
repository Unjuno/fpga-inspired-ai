"""Minimize distinct two-bit constant fields without moving bytes between beats."""
from pathlib import Path
from itertools import permutations
import sys
import numpy as np
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage302'))
from route_mix import verify,build,collect,plan
from compose import thresholds

BASE = ('floor4','floorchannel','nearchannel','exact')
MODES = [f'{p}_{order}' for p in BASE for order in ('rank','match','shuffle')]


def pack(mode):
    p,order = mode.split('_')
    cuts = (plan(p)[1] if p.endswith('channel') else thresholds(p)).numpy().reshape(4,8)
    fields = ((cuts[:,:,None]+128)>>np.arange(0,8,2))&3
    rng = np.random.default_rng(303)
    perms = np.array(list(permutations(range(8)))) if order=='match' else None
    prior = []
    indices = []
    for beat,row in enumerate(fields):
        if order=='rank':
            idx = cuts[beat].argsort(kind='stable')
        elif order=='shuffle':
            idx = rng.permutation(8)
        elif not prior:
            idx = np.arange(8)
        else:
            # Lane by incoming byte. Charge one per previously unseen field.
            cost = (np.array(prior)[:,:,None,:]!=row[None,None,:,:]).all(0).sum(-1)
            idx = perms[cost[np.arange(8),perms].sum(1).argmin()]
        prior.append(row[idx])
        indices.extend((8*beat+idx).tolist())
    assert all(i//8==j//8 for i,j in enumerate(indices))
    assert sorted(indices)==list(range(32))
    return indices,cuts.flatten()[indices].tolist()


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        indices,limits = pack(mode)
        verify(ROOT,mode,limits,build('pairs',limits))
    else:
        collect(ROOT,MODES)
        with (ROOT/'layout.csv').open('w') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow(['mode','beat','lane','channel','cut'])
            for mode in MODES:
                indices,limits = pack(mode)
                for i,(j,c) in enumerate(zip(indices,limits)):
                    out.writerow([mode,i//8,i%8,3*j,c])
