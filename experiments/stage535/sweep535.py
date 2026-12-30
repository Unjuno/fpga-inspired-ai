"""Test causal one-way release against static schedules at a common clock."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage531'))
from time531 import demands, model, TAILS, SKEWS

STATIC = ('wait_strict','wait_bypass','both')
THRESHOLDS = ('8','16','24','32','48','64','96')


def trial(m,h,t,k,s,spread):
    delay,blocks = demands(h,t,k,s,spread)
    cap = None if m in STATIC[:2] else 3
    return model(16,'tail',s,'strict' if m=='wait_strict' else 'bypass',delay,
                 limit=cap,reuse=False,block_override=blocks,
                 release_after=int(m) if m.isdigit() else None)


def evaluate(job):
    m,p,h,t,k,s,spread = job
    trace,stats = trial(m,h,t,k,s,spread)
    released = stats[4] if m.isdigit() else 0
    lead = peak = 0
    for i,r in enumerate(trace):
        if r[1]:
            lead += 1 if r[2]<2048 else -1
            peak = max(peak,abs(lead))
            if (m.isdigit() or m=='both') and (not released or i<released):
                assert abs(lead)<=3
    assert lead==0
    return (*job,len(trace),len(trace)/h,released,peak)


def write(root,jobs):
    with (root/'raw.csv').open('w') as f, ProcessPoolExecutor(4) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('policy placement mhz tail_ns skew seed spread cycles us released peak'.split())
        out.writerows(pool.map(evaluate,jobs,chunksize=24))


if __name__=='__main__':
    write(ROOT,((m,0,100,t,k,s,0) for m in STATIC+THRESHOLDS for t in TAILS
                for k in SKEWS for s in range(83,99)))
