"""Exhaust sparse XOR fan-in choices with a co-occurrence histogram."""
import csv
import itertools
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage271'))
from coloring import calibration,collect,T,run

SETTINGS = [(32,f'{size}_{limit}') for size in (4,8,16) for limit in (0,1,2,3)]


def fit(seed):
    top = calibration(seed)
    choices = np.array(list(itertools.product(range(6),repeat=6)),dtype=np.int32)
    degree = np.stack([(choices==j).sum(1) for j in range(1,6)]).max(0)
    # Each high-bit difference determines a unique colliding low-bit difference.
    hi = np.arange(64,dtype=np.int32)
    lo = np.zeros((len(choices),64),dtype=np.int32)
    for bit in range(6):
        masks = np.array([0,1,2,4,8,16],dtype=np.int32)[choices[:,bit]]
        lo ^= masks[:,None]*((hi>>bit)&1)
    diffs = (hi<<5)|lo
    orders = {}
    with (ROOT/f'rows_taps_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for size in (4,8,16):
            i,j = np.triu_indices(size,1)
            hist = np.bincount((top[:,i]^top[:,j]).ravel(),minlength=2048)
            scores = hist[diffs].sum(1)
            for limit in (0,1,2,3):
                valid = np.flatnonzero(degree<=limit)
                winner = valid[scores[valid].argmin()]
                layout = f'{size}_{limit}'
                taps = ''.join(map(str,choices[winner]))
                ids = np.arange(2048)
                bank = (ids&31)^lo[winner,ids>>5]
                assert (np.bincount(bank)==64).all()
                assert sum(int((bank[top[:,a]]==bank[top[:,b]]).sum()) for a,b in zip(i,j))==scores[winner]
                orders[layout] = T.tensor(bank.argsort(kind='stable'))
                out.writerow([seed,layout,taps,len(valid),scores[winner]])
    return orders


if __name__=='__main__':
    if len(sys.argv)>1:
        seed = int(sys.argv[1])
        maps = fit(seed)
        def select(keys,k,mode):
            top = keys[:,:,maps[mode]].reshape(*keys.shape[:2],k,-1).topk(2).values
            return (-top[:,:,:,0])%2048,top[:,:,:,1].amax(2)//2048
        run(seed,ROOT,SETTINGS,select)
    else:
        collect(ROOT,SETTINGS)
        parts = [(ROOT/f'rows_taps_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==12 for p in parts)
        (ROOT/'taps.csv').write_text('seed,layout,taps,choices,collisions\n'+''.join(parts))
