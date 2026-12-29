"""Replay service queue with finite capacity and backpressure."""
import csv
from collections import deque
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage73'))
from cluster import assign,traces,detect


def simulate(events,length,service,capacity):
    pending = deque()
    stall = peak = 0
    for index in events:
        arrival = int(index)+stall
        while pending and pending[0]<=arrival:
            pending.popleft()
        if len(pending)==capacity:
            free = pending.popleft()
            stall += free-arrival
            arrival = free
        finish = (pending[-1] if pending else arrival)+service
        pending.append(finish)
        peak = max(peak,len(pending))
    cycles = max(length+stall,pending[-1] if pending else 0)
    assert peak<=capacity and cycles>=len(events)*service
    return peak,stall,cycles


def main():
    plans = {}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain layer bits policy trace service capacity tiles events peak stall cycles'.split())
        for domain,i,t in traces():
            for bits in (15,16):
                _,flags = detect(t,bits)
                for policy in ('native','frequency','overlap'):
                    key = i,bits,policy
                    if domain=='cal':
                        plans[key] = assign(flags,8,policy)
                        continue
                    retry = flags[:,plans[key]].reshape(-1,8).any(1)
                    for trace in ('observed','shuffle'):
                        stream = retry if trace=='observed' else np.random.default_rng(74).permutation(retry)
                        events = np.flatnonzero(stream)
                        for service in (4,16):
                            for capacity in (1,4,16,64):
                                out.writerow([domain,*key,trace,service,capacity,len(stream),len(events),
                                              *simulate(events,len(stream),service,capacity)])
            f.flush()


if __name__=='__main__':
    main()
