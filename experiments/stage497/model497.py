"""Bounded tagged reads with one return port and in-order retirement."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
DEPTHS = (1,2,4,8,16)
PROFILES = ('fast','fixed','jitter','tail')
SEEDS = (41,42,43,44)
JOBS = 64


def model(depth,profile,seed,jobs=JOBS,policy="due",period=1,delay_override=None):
    assert depth in DEPTHS and jobs%2==0
    assert policy in ("due","ordered","oldest") and period>=1
    rng = np.random.default_rng(seed)
    n = jobs*4
    delay = {'fast':np.ones(n,int),'fixed':np.full(n,12),
             'jitter':rng.integers(1,25,n),'tail':np.where(rng.random(n)<0.08,64,3)}[profile]
    # Each transaction sees the same number of refused cycles at every depth.
    if delay_override is not None:
        delay = np.asarray(delay_override)
        assert delay.shape==(n,) and np.all(delay>=1)
    blocks = np.zeros(n,int) if profile in ('fast','fixed') else rng.integers(0,4,n)
    pending = []
    filled = set()
    due = {}
    sent = retired = free = peak = overtakes = hol = stalls = 0
    t = 0
    start = 2  # admission on edge 0 and dispatch on edge 1
    trace = []
    def address(k):
        return ((k//4%2)*512+k//8)*4+k%4
    while retired<n or due:
        assert t<100000
        pop = t>=free and retired in filled
        if t>=free and filled and retired not in filled:
            hol += 1
        request = sent<n and t>=start and (sent-retired<depth or pop)
        accept = request and blocks[sent]==0
        item = None
        if pending and t%period==0:
            if policy=="due":
                item = min(pending)
            elif policy=="ordered":
                item = pending[0]
            else:
                item = next((entry for entry in pending if entry[0]<=t),None)
        response = item is not None and item[0]<=t
        returned = 0
        if response:
            pending.remove(item)
            returned = item[1]
            overtakes += int(any(k<returned for _,k in pending))
            filled.add(returned)
        trace.append((request,accept,address(sent) if request else 0,sent%depth,
                      response,returned%depth,address(returned) if response else 0,
                      pop,due.pop(t,-1)))
        if request and not accept:
            blocks[sent] -= 1
            stalls += 1
        if accept:
            pending.append((t+int(delay[sent]),sent))
            sent += 1
            if sent%4==0:
                start = t+2
        if pop:
            filled.remove(retired)
            free = t+4
            if retired%4==3:
                due[t+8] = address(retired)//4
            retired += 1
        peak = max(peak,sent-retired)
        assert 0<=sent-retired<=depth
        t += 1
    assert sent==n and not pending and not filled
    return trace,[t,peak,overtakes,hol,stalls]


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('profile seed depth cycles peak overtakes blocked refused'.split())
        for profile in PROFILES:
            for seed in SEEDS:
                for d in DEPTHS:
                    out.writerow([profile,seed,d,*model(d,profile,seed)[1]])
