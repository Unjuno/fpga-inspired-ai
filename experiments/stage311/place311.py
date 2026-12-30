"""Equal-budget placement walks on packed precision masks."""
from pathlib import Path
import csv
import math
import sys
import tempfile
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage306'))
from search306 import cluster,T,Trace,calibration,cuts,replay,MODES

METHODS = ('random','greedy','anneal','reheat')
SEEDS = range(12)
STEPS = 96


def temperature(method,t):
    if method=='anneal':
        return 12*(0.25/12)**((t-1)/(STEPS-1))
    if method=='reheat':
        return 12*(0.25/12)**(((t-1)%32)/31)
    return 0.


def subset(rng):
    return sum(1<<int(i) for i in rng.choice(32,16,replace=False))


def exchange(mask,rng):
    high = [i for i in range(32) if mask>>i&1]
    low = [i for i in range(32) if not mask>>i&1]
    return mask^(1<<high[rng.integers(16)])^(1<<low[rng.integers(16)])


def main():
    jobs = [(m,s) for m in METHODS for s in SEEDS]
    rngs = [np.random.default_rng(31100+s) for _,s in jobs]
    current = [subset(r) for r in rngs]
    values = [-1]*len(jobs)
    best = [-1]*len(jobs)
    Trace.traces.clear()
    cluster.MAPS = {'check':(T.arange(32),cuts(current[0]))}
    with tempfile.TemporaryDirectory() as tmp:
        cluster.run(116,Path(tmp),['check'],Trace,calibration)
        with (Path(tmp)/'rows_116.csv').open() as f:
            expected = [int(r[8]) for r in csv.reader(f)]
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['method','seed','step','mask',*MODES,'total','temperature','draw','accept','best'])
        for t in range(STEPS+1):
            proposals = [x if t==0 else subset(r) if m=='random' else exchange(x,r)
                         for (m,_),x,r in zip(jobs,current,rngs)]
            masks = np.array(proposals,dtype=np.uint32)
            assert np.all(np.bitwise_count(masks)==16)
            results = np.stack([replay(trace,masks) for trace in Trace.traces])
            if t==0:
                assert results[:,0].flatten().tolist()==expected
            for j,((m,s),row) in enumerate(zip(jobs,results.sum(2).T)):
                score = int(row.sum())
                temp = temperature(m,t) if t else 0.
                draw = rngs[j].random()
                delta = score-values[j]
                accept = delta>=0 or (temp>0 and draw<math.exp(delta/temp))
                if accept:
                    current[j],values[j] = proposals[j],score
                best[j] = max(best[j],score)
                out.writerow([m,s,t,proposals[j],*row,score,temp,draw,int(accept),best[j]])


if __name__=='__main__':
    main()
