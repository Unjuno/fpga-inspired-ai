from pathlib import Path
from collections import defaultdict
import csv


def read(stage):
    with (Path(__file__).resolve().parent.parent/f'stage{stage}/raw.csv').open() as f:
        return list(csv.DictReader(f))


for stage,keys in [(458,['start','mode','gating']),(459,['start']),(460,['policy'])]:
    groups = defaultdict(list)
    for r in read(stage):
        groups[tuple(r[k] for k in keys)].append(int(r['total']))
    for key,values in groups.items():
        print(stage,*key,sum(values),end=' ')
        if stage==460:
            prior = groups['prior',]
            print(sum(a<b for a,b in zip(values,prior)),round(100*(1-sum(values)/sum(prior)),4))
        else:
            print()
