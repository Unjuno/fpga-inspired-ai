"""Replay exact skip decisions over a bank of width masks."""
from pathlib import Path
from itertools import combinations
import tempfile
import sys
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage301'))
from allocation301 import T,cluster,thresholds,plan,corpus

MODES = cluster.MODES
SAMPLE = np.random.default_rng(306).choice(319,64,replace=False)


def calibration():
    names,rows = corpus()
    return [names[i] for i in SAMPLE],rows[SAMPLE]


def candidates():
    base = np.flatnonzero(plan('floorchannel')[0].numpy()==4)
    yield 'start',base
    for i in base:
        for j in sorted(set(range(32))-set(base)):
            yield 'swap',[x for x in base if x!=i]+[j]
    for lanes in combinations(range(8),4):
        yield 'lane',[i for i in range(32) if i%8 in lanes]
    rng = np.random.default_rng(3061)
    for _ in range(256):
        yield 'random',rng.choice(32,16,replace=False)


def cuts(mask):
    promote = T.tensor([bool(mask>>i&1) for i in range(32)])
    return T.where(promote,thresholds('floor4'),thresholds('floor2'))


class Trace(cluster.Cluster):
    traces = []

    def __init__(self,policy,n):
        super().__init__(policy,n)
        self.history = []
        self.rows = []
        self.traces.append(self.rows)

    def step(self,current,keys,top,first,seq,hidden):
        # Final prefix alone decides whether the anchor avoids a scan.
        ok = T.zeros(len(keys),32,dtype=T.bool)
        for j,(v,ids,cut) in enumerate(self.history):
            best = keys.gather(1,ids).amax(1)
            ok[:,j] = best//2048 > cut+(current-v).amax(-1).sum(-1)
            assert T.all(~ok[:,j] | (best==keys.amax(1)))
        self.history.append((current,(-top[:,:32])%2048,top[:,32]//2048))
        self.rows.append((cluster.quantize(hidden)[:,::3].numpy(),ok.numpy()))
        super().step(current,keys,top,first,seq,hidden)


def replay(trace,masks):
    x,ok = (np.stack(a) for a in zip(*trace))
    def tags(p):
        bits = x>=thresholds(p).numpy()
        return (bits.astype(np.uint32)<<np.arange(32,dtype=np.uint32)).sum(-1,dtype=np.uint32)
    low,high = tags('floor2'),tags('floor4')
    n = x.shape[1]
    batch = np.arange(n)
    slots = np.zeros((len(masks),n,4),dtype=np.int32)
    skips = np.zeros((len(masks),n),dtype=np.int32)
    for t in range(1,32):
        lo = low[t,:,None]^low[slots,batch[:,None]]
        hi = high[t,:,None]^high[slots,batch[:,None]]
        distance = np.bitwise_count(lo^((lo^hi)&masks[:,None,None]))
        # Newest first. Empty slots duplicate the oldest entry.
        anchor = np.take_along_axis(slots,distance.argmin(2,keepdims=True),2)[...,0]
        passed = ok[t,batch,anchor]
        skips += passed
        slots[:,:,1:] = np.where(passed[:,:,None],slots[:,:,1:],slots[:,:,:3])
        slots[:,:,0] = np.where(passed,slots[:,:,0],t)
    return skips


def main():
    groups,sets = zip(*candidates())
    masks = np.array([sum(1<<int(i) for i in s) for s in sets],dtype=np.uint32)
    assert np.all(np.bitwise_count(masks)==16)
    cluster.MAPS = {'start':(T.arange(32),cuts(int(masks[0])))}
    Trace.traces.clear()
    with tempfile.TemporaryDirectory() as tmp:
        cluster.run(116,Path(tmp),['start'],Trace,calibration)
        results = np.stack([replay(trace,masks) for trace in Trace.traces])
        with (Path(tmp)/'rows_116.csv').open() as f:
            assert results[:,0].flatten().tolist()==[int(r[8]) for r in csv.reader(f)]
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['id','group','mask',*MODES,'total'])
        for i,(group,mask,row) in enumerate(zip(groups,masks,results.sum(2).T)):
            out.writerow([i,group,int(mask),*row,row.sum()])


if __name__=='__main__':
    main()
