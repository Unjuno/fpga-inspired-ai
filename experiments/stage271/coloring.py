"""Fit balanced ID placement using earlier co-occurrences only."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage270'))
from local_depth import collect
from partition import T,trial,read,packed,unique,both,tables,run

SETTINGS = [(k,m) for k in (16,32,64) for m in ('random','stripe','graph','weighted')]


def place(order,edges,k):
    size = 2048//k
    cost = np.zeros((2048,k),dtype=np.int64)
    counts = np.zeros(k,dtype=np.int64)
    bank = np.empty(2048,dtype=np.int64)
    for i in order:
        # Break conflict ties with occupancy, then bank number.
        j = np.where(counts<size,cost[i]*(size+1)+counts,np.iinfo(np.int64).max).argmin()
        bank[i] = j
        counts[j] += 1
        cost[:,j] += edges[i]
    assert (counts==size).all()
    return bank.argsort(kind='stable')


@T.no_grad()
def calibration(seed):
    model = trial.make('A',34101,'eager').eval()
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    _,seq = both()
    groups = []
    for _,z in tables(seq[:319],model,q,s,index,codes,inv):
        keys = z.long()*2048-T.arange(2048)
        groups.append((-keys.topk(16).values%2048).reshape(-1,16))
    return T.cat(groups).numpy()


def fit(seed):
    top = calibration(seed)
    order = (-np.bincount(top.ravel(),minlength=2048)).argsort(kind='stable')
    maps = {}
    for k in (16,32,64):
        maps[k,'random'] = np.random.default_rng(271).permutation(2048)
        maps[k,'stripe'] = order.reshape(-1,k).T.flatten()
    for mode in ('graph','weighted'):
        edges = np.zeros((2048,2048),dtype=np.int32)
        weight = 1 if mode=='graph' else np.minimum.outer(np.arange(16,0,-1),np.arange(16,0,-1))
        np.add.at(edges,(top[:,:,None],top[:,None,:]),weight)
        for k in (16,32,64):
            maps[k,mode] = place(order,edges,k)
    assert all(np.array_equal(np.sort(m),np.arange(2048)) for m in maps.values())
    return {key:T.tensor(m) for key,m in maps.items()}


if __name__=='__main__':
    if len(sys.argv)>1:
        seed = int(sys.argv[1])
        maps = fit(seed)
        def select(keys,k,mode):
            top = keys[:,:,maps[k,mode]].reshape(*keys.shape[:2],k,-1).topk(2).values
            return (-top[:,:,:,0])%2048,top[:,:,:,1].amax(2)//2048
        run(seed,ROOT,SETTINGS,select)
    else:
        collect(ROOT,SETTINGS)
