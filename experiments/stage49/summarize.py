from collections import defaultdict
from pathlib import Path
import csv
from statistics import mean

totals = defaultdict(lambda:[0,0.])
with Path(__file__).with_name('raw.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows)==506
for r in rows:
    n = int(r['tokens'])
    pair = totals[r['kind'],r['removed'],r['rule'],r['seed']]
    pair[0] += n
    pair[1] += n*float(r['nll'])
groups = defaultdict(list)
for key,(n,total) in totals.items():
    groups[key[:-1]+(n,)].append(total/n)
for key,values in sorted(groups.items()):
    print(*key,mean(values),min(values),max(values))
