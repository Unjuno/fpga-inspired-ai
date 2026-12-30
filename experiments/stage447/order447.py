"""Choose a common term order for all 16 projections in each input group."""
from itertools import permutations
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage445'))
from vectors445 import T,Decoder,build,corpus,operands,streams,check


def transitions(x,q,order,gated):
    a,b=streams(x,q,order)
    a=np.broadcast_to(a[:,None],b.shape)
    prod=a*b
    sums=prod.reshape(-1,4,4).cumsum(axis=1).reshape(-1,4)
    active=(prod!=0) if gated else np.ones_like(prod,dtype=bool)
    if gated:
        last=np.maximum.accumulate(np.where(active,np.arange(1,len(a)+1)[:,None],0),axis=0)
        def hold(v):
            return np.vstack([np.zeros((1,4),dtype=np.int64),v])[last,np.arange(4)]
        a,b,prod=map(hold,(a,b,prod))
    counts=[]
    for v,bits in ((a,8),(b,6),(prod,14),(sums,15),(active.astype(np.int64),1)):
        diff=v^np.roll(v,1,axis=0)
        diff[0]=v[0]
        counts.append(np.bitwise_count(diff&((1<<bits)-1)).sum(1,dtype=np.int64))
    counts[-1][-1]+=int(active[-1].sum())
    return np.stack(counts,axis=1)


def calibrate(x,q):
    perms=np.array(list(permutations(range(4))))
    scores=[]
    for p in perms:
        counts=transitions(x,q,np.tile(p,(24,1)),False)
        # Optimize only within each contiguous 16-beat group. Ignore boundaries.
        scores.append(counts.reshape(len(x),24,16,5)[:,:,1:].sum(axis=(0,2)))
    costs=np.stack(scores)
    return {'identity':np.tile(perms[0],(24,1)),
            'weight':perms[costs[:,:,1].argmin(0)],
            'joint':perms[costs[:,:,:4].sum(2).argmin(0)]}


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,train=corpus(ROOT.parent/'stage352')
    _,test=corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f, (ROOT/'orders.csv').open('w') as h:
        wr=csv.writer(f,lineterminator='\n')
        params=csv.writer(h,lineterminator='\n')
        wr.writerow('seed block order mode x_bits w_bits product_bits acc_bits enable_bits'.split())
        params.writerow('seed order group a b c d'.split())
        for seed in (116,117,118):
            dec=Decoder(api,seed)
            x,q,_=operands(dec,train,4)
            tables=calibrate(x,q)
            for name,order in tables.items():
                for i,p in enumerate(order):
                    params.writerow([seed,name,i,*p])
            for block in (0,2):
                x,q,sums=operands(dec,test,block)
                for name,order in tables.items():
                    a,b=streams(x,q,order)
                    assert np.array_equal((a[:,None]*b).reshape(-1,4,4).sum(1).reshape(sums.shape),sums)
                    for mode in ('dense','both'):
                        wr.writerow([seed,block,name,mode,*transitions(x,q,order,mode=='both').sum(0)])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
