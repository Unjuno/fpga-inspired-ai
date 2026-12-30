"""Sampled balanced pair exchanges with optional locking and best-prefix rollback."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage311'))
from place311 import subset,cluster,T,Trace,calibration,cuts,replay,MODES,SEEDS

METHODS = ('walk','lock','rollback','both','hill')


class Walk:
    def __init__(self,method,seed):
        self.method = method
        self.rng = np.random.default_rng(31100+seed)
        self.mask = subset(self.rng)
        self.value = -1
        self.locked = 0
        self.prefix = (-1,self.mask)

    def propose(self,t):
        if not t:
            return [self.mask]
        free = [i for i in range(32) if not self.locked>>i&1]
        hi = [i for i in free if self.mask>>i&1]
        lo = [i for i in free if not self.mask>>i&1]
        pairs = self.rng.choice(len(hi)*len(lo),4,replace=False)
        return [self.mask^(1<<hi[i//len(lo)])^(1<<lo[i%len(lo)]) for i in pairs]

    def advance(self,t,mask,value):
        if self.method!='hill' or value>=self.value:
            if self.method in ('lock','both'):
                self.locked |= self.mask^mask
            self.mask,self.value = mask,value
        if self.value>self.prefix[0]:
            self.prefix = self.value,self.mask
        if t%8==0:
            if self.method in ('rollback','both'):
                self.value,self.mask = self.prefix
            self.locked = 0
            self.prefix = self.value,self.mask


def run_search(root,jobs,prepare=None):
    Trace.traces.clear()
    cluster.MAPS = {'check':(T.arange(32),cuts(next(iter(jobs.values())).mask))}
    with tempfile.TemporaryDirectory() as tmp:
        cluster.run(116,Path(tmp),['check'],Trace,calibration)
        with (Path(tmp)/'rows_116.csv').open() as f:
            expected = [int(r[8]) for r in csv.reader(f)]
    if prepare is not None:
        prepare(jobs,Trace.traces)
    with (root/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['method','seed','step','round','before','mask',*MODES,'total','selected','after'])
        for t in range(25):
            proposals = [w.propose(t) for w in jobs.values()]
            results = np.stack([replay(trace,np.array(proposals,dtype=np.uint32).ravel())
                                for trace in Trace.traces])
            if t==0:
                assert results[:,0].flatten().tolist()==expected
            scores = results.sum(2).T.reshape(len(jobs),-1,len(MODES))
            for ((m,s),walk),masks,block in zip(jobs.items(),proposals,scores):
                before = walk.mask
                j = block.sum(1).argmax()
                walk.advance(t,masks[j],int(block[j].sum()))
                for i,(mask,row) in enumerate(zip(masks,block)):
                    step = 4*t-3+i if t else 0
                    out.writerow([m,s,step,t,before,mask,*row,row.sum(),int(i==j),walk.mask])


if __name__=='__main__':
    run_search(ROOT,{(m,s):Walk(m,s) for m in METHODS for s in SEEDS})
