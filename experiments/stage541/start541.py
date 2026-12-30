"""Compare startup guards with paired word deadlines and delayed first heads."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage542'))
from arm542 import MODES, design
from time531 import demands, model, TAILS, SKEWS

ALL = ('reset8','reset16',*MODES)


def trial(m,h,t,k,s,stress):
    delay,blocks = demands(h,t,k,s,4)
    if stress:
        # Preserve the latency multiset and put the two slowest reads first.
        for target in (0,4):
            i = max((j for j in range(256) if target==0 or j!=0),key=delay.__getitem__)
            delay[target],delay[i] = delay[i],delay[target]
    arm = m.rstrip('0123456789')
    n = int(m[len(arm):])
    return model(16,'tail',s,'bypass',delay,limit=3,reuse=False,block_override=blocks,
                 release_after=n,arm=arm)


def evaluate(job):
    m,p,h,t,k,s,stress = job
    trace,stats = trial(m,h,t,k,s,stress)
    reply,pop = (next(i+1 for i,r in enumerate(trace) if r[j]) for j in (4,7))
    assert reply<pop
    return (*job,len(trace),len(trace)/h,stats[4],reply,pop)


def write(root,jobs):
    with (root/'raw.csv').open('w') as f, ProcessPoolExecutor(4) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('policy placement mhz tail_ns skew seed stress cycles us released reply pop'.split())
        out.writerows(pool.map(evaluate,jobs,chunksize=24))


if __name__=='__main__':
    write(ROOT,((m,0,100,t,k,s,z) for m in ALL for t in TAILS
                for k in SKEWS for s in range(99,115) for z in (0,1)))
