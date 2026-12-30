"""Fit gates on calibration data only and score the two evaluation archives."""
from contextlib import ExitStack
from pathlib import Path
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUDGETS = (0,1,2,3,4)
ADDRESSES = ('context','count','joint')


def address(x,kind):
    n,d,p,q,agree,repeat = x.T
    if kind=='context':
        bits = (n>0,n>=4,d>=2,n>=16)
    elif kind=='count':
        bits = (n>0,p>=.5,p>=.875,repeat)
    elif kind=='joint':
        bits = (n>0,p>=.5,q>=.5,agree)
    else:
        raise ValueError(kind)
    return np.stack(bits,1).astype(int)@np.array([1,2,4,8])


def fit(x,loss,kind,level,prior=32):
    # Level zero selects either expert. Level four has all 17 weights.
    grid = np.arange(0,17,16>>level)
    a = address(x,kind)
    cost = np.zeros((16,len(grid)))
    np.add.at(cost,a,loss[:,grid])
    cost += prior*loss[:,grid].mean(0)
    return grid[cost.argmin(1)]


def routes(x,loss):
    const = int(loss.mean(0).argmin())
    for name,v in [('neural',0),('counts',16),('half',8),('tuned',const)]:
        yield 562,name,'constant',np.full(16,v)
    for kind in ADDRESSES:
        for level in BUDGETS:
            yield 563 if level in (0,4) else 564,str(level),kind,fit(x,loss,kind,level)
    # Force the count path for sufficiently confident predictions.
    table = fit(x,loss,'count',4)
    for threshold in (4,8,10,12,14,15,16):
        yield 565,str(threshold),'count',table


def select(x,stage,policy,kind,table):
    if kind=='constant':
        return np.full(len(x),table[0])
    weights = table[address(x,kind)]
    if stage==565:
        weights = np.where(x[:,2]>=int(policy)/16,16,weights)
    return weights


def main(folder):
    with ExitStack() as stack:
        files = {}
        for n in range(562,566):
            f = stack.enter_context((ROOT/f'stage{n}'/'raw.csv').open('w'))
            files[n] = csv.writer(f,lineterminator='\n')
            files[n].writerow('seed policy address domain n nll acc skip table'.split())
        for seed in range(201,207):
            with np.load(folder/f'{seed}_352.npz') as cal:
                gates = list(routes(cal['x'],cal['loss']))
            for domain in (329,364):
                with np.load(folder/f'{seed}_{domain}.npz') as test:
                    x,loss,hit = test['x'],test['loss'],test['hit']
                idx = np.arange(len(x))
                for n,policy,kind,table in gates:
                    w = select(x,n,policy,kind,table)
                    skip = int((w==16).sum()) if kind!='joint' else 0
                    files[n].writerow([seed,policy,kind,domain,len(x),loss[idx,w].mean(),
                                       hit[idx,w].mean(),skip,' '.join(map(str,table))])


if __name__=='__main__':
    main(Path(sys.argv[1]))
