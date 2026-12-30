"""Alternate exact permutation scheduling and minimum-cost parity bases."""
from itertools import permutations
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage454'))
from recode454 import (T, Decoder, corpus, build, operands, fields, pack,
                       WIDTHS, schedule, changes, table, streams)

PERMS = np.array(list(permutations(range(4))))


def encoded(data,order,codes):
    return pack([c[x] for c,x in zip(codes,fields(data,order))])


def costs(words):
    # [position, group, permutation, beat]. Same schedule for all positions.
    pop = np.bitwise_count
    cost = pop(words[:,:,:,1:] ^ words[:,:,:,:-1]).sum((0,3),dtype=np.int64)
    first,last = words[:,:,:,0],words[:,:,:,-1]
    cost[0] += pop(first[0,0])
    edges = pop(last[:,:-1,:,None] ^ first[:,1:,None,:]).sum(0,dtype=np.int64)
    wrap = pop(last[:-1,-1,:,None] ^ first[1:,0,None,:]).sum(0,dtype=np.int64)
    return cost,edges,wrap


def solve(words):
    return shortest(*costs(words))


def shortest(cost,edges,wrap):
    n = cost.shape[1]
    dp = np.full((n,n),10**15,dtype=np.int64)
    np.fill_diagonal(dp,cost[0])
    parents = []
    for edge,node in zip(edges,cost[1:]):
        paths = dp[:,:,None]+edge[None,:,:]
        parents.append(paths.argmin(1))
        dp = paths.min(1)+node
    total = dp+wrap.T
    start,end = np.unravel_index(total.argmin(),total.shape)
    path = [end]
    for parent in reversed(parents):
        path.append(parent[start,path[-1]])
    assert path[-1]==start
    return path[::-1],int(total.min())


def optimize(train,initial,mode):
    order = initial
    seen = set()
    for step in range(20):
        if order.tobytes() in seen:
            return
        seen.add(order.tobytes())
        codes = [table(w,mode,x) for w,x in zip(WIDTHS,fields(train,order))]
        current = changes(encoded(train,order,codes))
        if step:
            assert current<=best
        words = np.stack([encoded(train,np.tile(p,(24,1)),codes).reshape(-1,24,16)
                          for p in PERMS],axis=2)
        path,best = solve(words)
        nxt = PERMS[path]
        assert changes(encoded(train,nxt,codes))==best<=current
        yield step,order,codes,current,best
        if best==current:
            return
        order = nxt
    raise RuntimeError('iteration cap reached')


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed start mode step train next_cost block0 block2 schedule'.split())
        for seed in (116,117,118):
            dec = Decoder(api,seed)
            calibration = operands(dec,train,4)
            tests = [operands(dec,test,b) for b in (0,2)]
            for start,initial in [('identity',np.tile(PERMS[0],(24,1))),('joint',schedule(seed))]:
                for mode in ('binary','xor2','full'):
                    for step,order,codes,current,best in optimize(calibration,initial,mode):
                        counts = []
                        for data in tests:
                            a,b = streams(*data[:2],order)
                            sums = (a[:,None]*b).reshape(-1,4,4).sum(1)
                            assert np.array_equal(sums.reshape(data[2].shape),data[2])
                            counts.append(changes(encoded(data,order,codes)))
                        out.writerow([seed,start,mode,step,current,best,*counts,
                                      ''.join(map(str,order.flatten()))])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
