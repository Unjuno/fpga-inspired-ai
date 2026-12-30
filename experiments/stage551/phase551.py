"""Swap paired half-stream latency patterns without changing the word histogram."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
for n in (546,548):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from recover546 import Recovery, MODES, design as reversible, model
from routed548 import routes
from watch536 import design as once

PAIRS = ('BF','FB','BS','SB','BT','TB','ST','TS')
POLICIES = ('once',*MODES)
CONTROLS = ('fixed','bypass','seven')


def demands(seed,pair,h,span=16):
    rng = np.random.default_rng(seed)
    offsets = rng.choice(64,8,replace=False)
    noise = rng.integers(-4,5,128)
    wait = rng.integers(0,4,128)*10
    wait = np.where(wait,wait+rng.integers(-4,5,128),0)
    def half(mode):
        delay = np.full(128,30)
        flow = np.arange(8)%2 if mode in 'BF' else int(mode=='T')
        delay[offsets//4*8+flow*4+offsets%4] = dict(B=1280,F=320,S=640,T=640)[mode]
        return delay+noise
    delay = np.concatenate([half(m) for m in pair])
    assert span in (1,2,4,8,16)
    order = np.arange(256).reshape(2,-1,span*8).transpose(1,0,2).flatten()
    delay = delay[order]
    assert (delay>100).sum()==16
    return np.ceil(delay*h/1000).astype(int),np.ceil(np.tile(wait,2)[order]*h/1000).astype(int)


def trial(m,h,pair,s,span=16):
    delay,blocks = demands(s,pair,h,span)
    ctrl = Recovery('once' if m in CONTROLS else m)
    if m=='seven':
        ctrl.bound = 7
    if m in ('fixed','bypass'):
        ctrl.loose = m=='bypass'
        ctrl.bound = 128 if ctrl.loose else 3
    trace,_ = model(16,'tail',s,'bypass',delay,reuse=False,block_override=blocks,controller=ctrl)
    return trace,ctrl.history


def evaluate(job):
    m,p,h,pair,s = job
    trace,caps = trial(m,h,pair,s)
    mid = [next(i for i,r in enumerate(trace) if r[1] and r[2]==2048*j+64) for j in (0,1)]
    closed = [i for i in range(1,len(caps)) if caps[i]<caps[i-1]]
    return (*job,len(trace),len(trace)/h,*mid,len(closed),sum(i>=max(mid) for i in closed))


def write(root,jobs):
    with (root/'raw.csv').open('w') as f, ProcessPoolExecutor(4) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('policy placement mhz pair seed cycles us mid0 mid1 closed late'.split())
        out.writerows(pool.map(evaluate,jobs,chunksize=16))


if __name__=='__main__':
    write(ROOT,((m,0,100,k,s) for m in POLICIES+CONTROLS for k in PAIRS for s in range(139,171)))
