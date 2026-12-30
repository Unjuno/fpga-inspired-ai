"""Cycle model of issue lookahead with a per-context scoreboard."""
import csv
from pathlib import Path
from random import Random
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage406'))
from precision406 import groups,replay,State


def simulate(jobs,depth):
    states=[State() for _ in range(6)]
    pending=list(enumerate(jobs))
    busy={}
    tick=bypasses=blocked=max_skip=0
    while pending or busy:
        if pending:
            pos=next((i for i,(_,job) in enumerate(pending[:depth]) if job[0] not in busy),None)
            if pos is None:
                blocked+=1
            else:
                bypasses+=int(pos>0)
                max_skip=max(max_skip,pos)
                idx,(ctx,arm,probe,value,delay)=pending.pop(pos)
                assert states[ctx].decision()==(arm,probe)
                busy[ctx]=(tick+delay,idx,value)
        # A completed update frees its context for the following cycle.
        due=[k for k,(end,_,_) in busy.items() if end<=tick]
        if due:
            k=min(due,key=busy.get)
            states[k].push(busy.pop(k)[2])
        tick+=1
    return tick,blocked,bypasses,max_skip


if __name__=='__main__':
    data=groups()
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('path order seed depth cycles blocked bypasses max_skip'.split())
        for path in (0,1):
            rows=list(replay(data,path,14,4))
            for seed in range(16):
                rng=Random(seed)
                jobs=[(*x[:4],rng.randrange(3,14)) for x in rows]
                # Random interleaving preserves each context's own history.
                keys=list(range(len(jobs)))
                rng.shuffle(keys)
                priority=[jobs[i][0] for i in keys]
                queues=[[job for job in jobs if job[0]==k] for k in range(6)]
                shuffled=[queues[k].pop(0) for k in priority]
                for order,sequence in [('phase',jobs),('mixed',shuffled)]:
                    for depth in (1,2,4,8,16,32,96):
                        w.writerow([path,order,seed,depth,*simulate(sequence,depth)])
