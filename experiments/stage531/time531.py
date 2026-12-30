"""Replay per-word deadlines in nanoseconds on each routed clock."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage529'))
from control529 import model, design as deferred
from check526 import delays, design as capped
from path525 import base

TAILS = (320,640,960,1280)
SKEWS = ('even','0','1')
FIELDS = 'policy placement mhz tail_ns skew seed cycles us gap0 gap1'.split()


def routes():
    for stage in (528,530):
        with (ROOT.parent/f'stage{stage}'/'raw.csv').open() as f:
            for r in csv.DictReader(f):
                m = r['policy']
                if stage==530:
                    m = 'wait_'+m
                yield m,int(r['placement']),float(r['mhz'])


def design(codes,m):
    if m.startswith('wait_'):
        return deferred(codes,16,m[5:])
    if m=='strict':
        return base(codes,16,m)
    return capped(codes,16,m)


def demands(mhz,tail,skew,seed,spread=0):
    rng = np.random.default_rng(seed)
    rng.integers(1,25,256)
    rng.random(256)  # Match the Stage 516 draw order before refusal counts.
    wait = rng.integers(0,4,256)*10
    latency = np.where(delays(seed,skew)==64,tail,30)
    if spread:
        noise = np.random.default_rng([seed,531])
        wait = np.where(wait==0,0,wait+noise.integers(-spread,spread+1,256))
        latency = latency+noise.integers(-spread,spread+1,256)
    def ticks(ns):
        return np.ceil(ns*mhz/1000).astype(int)
    return ticks(latency),ticks(wait)


def trace_for(m,mhz,tail,skew,seed,spread=0):
    delay,blocks = demands(mhz,tail,skew,seed,spread)
    mode = m.removeprefix('wait_')
    cap = None if mode in ('strict','bypass') else 3
    return model(16,'tail',seed,'bypass' if cap else mode,delay,
                 limit=cap,reuse=m in ('strict','base','parallel'),block_override=blocks)[0]


def evaluate(job):
    m,p,mhz,tail,skew,seed,*options = job
    trace = trace_for(m,mhz,tail,skew,seed,*options)
    times = [[],[]]
    for t,r in enumerate(trace):
        if r[-1]>=0:
            times[r[-1]//512].append(t)
    gaps = [max(b-a for a,b in zip(v,v[1:])) for v in times]
    return (*job[:6],len(trace),len(trace)/mhz,*gaps)


def write(root,jobs):
    with (root/'raw.csv').open('w') as f, ProcessPoolExecutor(4) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(FIELDS)
        out.writerows(pool.map(evaluate,jobs,chunksize=24))


if __name__=='__main__':
    write(ROOT,((m,p,h,t,k,s) for m,p,h in routes() for t in TAILS
                for k in SKEWS for s in range(83,99)))
