"""Mean skips and paired differences across 12 initial masks."""
from pathlib import Path
import csv
from statistics import mean
root = Path(__file__).resolve().parent.parent


def final(stage):
    with (root/f'stage{stage}/raw.csv').open() as f:
        return {(r['method'],r['seed']):r for r in csv.DictReader(f) if r['budget']=='96'}


control = final(322)
runs = final(326)
for method in ('similar','distant'):
    for n in (1,2,4,8):
        rows = [runs[method+str(n),str(i)] for i in range(12)]
        diffs = [int(r['total'])-int(control['hill',r['seed']]['total']) for r in rows]
        if n==8:
            assert all(dict(r,method=method)==control[method,r['seed']] for r in rows)
        print(method,n,*(round(mean(int(r[k]) for r in rows),2) for k in ('calibration','total')),
              round(mean(diffs),2),sum(d>0 for d in diffs),diffs.count(0),sum(d<0 for d in diffs))
