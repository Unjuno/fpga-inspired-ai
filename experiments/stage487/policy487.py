"""Paired traces for two producers sharing a folded integer head."""
from collections import deque
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
MODES = ('rr','long','cap3','old')
PATTERNS = ('balanced','skew','rotate','probe')
RESERVES = (0,1,2,4)
SEEDS = (11,12,13,14)


def arrivals(pattern,seed):
    rng = np.random.default_rng(seed)
    # One descriptor contains four input beats. Each 256-cycle frame has
    # sixteen service opportunities. All producers retain blocked jobs.
    queues = [[],[]]
    for frame in range(24):
        counts = {'balanced':(8,8),'skew':(14,2),'rotate':(15,1) if frame%2==0 else (1,15),
                  'probe':(15,1)}[pattern]
        for i,n in enumerate(counts):
            offset = int(rng.integers(0,17))
            if pattern=='probe' and i==1:
                offset = int(rng.integers(80,161))
            if pattern=='balanced':
                offset += i*128
            queues[i].extend(frame*256+offset+4*j for j in range(n))
    return queues


def trial(pattern,seed,reserve,mode,trace=None):
    jobs = arrivals(pattern,seed)
    queued = [deque(),deque()]
    sent = [0,0]
    delays = [[],[]]
    stalls = [0,0]
    bypass = [0,0]
    skipped = [0,0]
    maximum = [0,0]
    admit = turn = streak = free = t = 0
    peak = [0,0]
    locked = None
    while sum(map(len,delays))<384:
        assert t<20000
        req = [sent[i]<len(jobs[i]) and jobs[i][sent[i]]<=t for i in (0,1)]
        sizes = list(map(len,queued))
        run = -1
        if t>=free and sum(sizes):
            if min(sizes)==0:
                run = int(sizes[1]>0)
            elif mode=='lock':
                run = locked
            elif mode=='rr' or (mode=='cap3' and streak>=3):
                run = turn
            elif mode=='old':
                run = int(queued[1][0][0]<queued[0][0][0])
            else:
                run = turn if sizes[0]==sizes[1] else int(sizes[1]>sizes[0])
        allowed = [req[i] and sizes[i]-(run==i)<8-reserve and sum(sizes)-(run>=0)<8
                   for i in (0,1)]
        push = admit if allowed[admit] else 1-admit if allowed[1-admit] else -1
        ids = [i*512+sent[i] for i in (0,1)]
        issued = queued[run][0][1] if run>=0 else 0
        if trace is not None:
            trace.append((int(req[0])+2*int(req[1]),*ids,int(t>=free),
                          0 if push<0 else 1<<push,int(run>=0),issued))
        for i in (0,1):
            stalls[i] += int(req[i] and push!=i)
            if run>=0 and sizes[i]:
                skipped[i] = 0 if run==i else skipped[i]+1
                bypass[i] += int(run!=i)
                maximum[i] = max(maximum[i],skipped[i])
        if run>=0:
            _,index = queued[run].popleft()
            delays[run].append(t-jobs[run][index%512])
            free = t+16
            streak = min(3,streak+1) if run!=turn else 1
            turn = 1-run
        if push>=0:
            queued[push].append((t,ids[push]))
            sent[push] += 1
            admit = 1-push
        if mode=='lock' and (run>=0 or locked is None):
            locked = next((i for i in (turn,1-turn) if queued[i]),None)
        assert sum(map(len,queued))<=8
        for i in (0,1):
            peak[i] = max(peak[i],len(queued[i]))
        t += 1
    for i in (0,1):
        assert len(delays[i])==len(jobs[i])
        yield [pattern,seed,reserve,mode,i,len(delays[i]),t+20,peak[i],stalls[i],
               bypass[i],maximum[i],sum(delays[i]),int(np.percentile(delays[i],95,method='higher')),max(delays[i])]


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('pattern seed reserve mode flow jobs cycles peak stalls skips max_skip wait_sum p95 worst'.split())
        for pattern in PATTERNS:
            for seed in SEEDS:
                for r in RESERVES:
                    for mode in MODES:
                        out.writerows(trial(pattern,seed,r,mode))
