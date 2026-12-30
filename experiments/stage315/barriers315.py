"""Exact bottleneck paths on the four-of-eight lane exchange graph."""
import csv
from pathlib import Path
ROOT = Path(__file__).resolve().parent


def load(n,metric):
    with (ROOT.parent/f'stage{n}/raw.csv').open() as f:
        return {int(r['mask']):int(r[metric]) for r in csv.DictReader(f) if r['group']=='lane'}


def solve(metric):
    train,test = load(306,metric),load(309,metric)
    assert train.keys()==test.keys() and len(train)==70
    assert all(m==(m&255)*0x01010101 and (m&255).bit_count()==4 for m in train)
    graph = {m:sorted(k for k in train if (k^m).bit_count()==8) for m in train}
    assert all(len(v)==16 for v in graph.values())
    peak = max(train.values())
    goals = {k for k,v in train.items() if v==peak}
    # Widest path from any global optimum, with vertex capacity equal to score.
    capacity = {k:peak if k in goals else -1 for k in train}
    remaining = set(train)
    while remaining:
        k = max(remaining,key=capacity.get)
        remaining.remove(k)
        for j in graph[k]:
            capacity[j] = max(capacity[j],min(capacity[k],train[j]))
    assert min(capacity.values())>=0
    for start in sorted(train):
        k,steps = start,0
        while True:
            nxt = max(graph[k],key=train.get)
            if train[nxt]<=train[k]:
                break
            k,steps = nxt,steps+1
        yield ([metric,start,train[start],peak,k,train[k],train[start]-capacity[start],
                      train[k]-capacity[k],steps,test[start],test[k]])



def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['metric','start','score','target','end','end_score','barrier','end_barrier','steps','test_start','test_end'])
        for metric in ('total','reference','greedy','full3'):
            out.writerows(solve(metric))


if __name__=='__main__':
    main()
