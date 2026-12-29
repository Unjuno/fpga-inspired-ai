from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

groups = defaultdict(list)
with Path(__file__).with_name("raw.csv").open() as f:
    for r in csv.DictReader(f):
        groups[int(r['tokens']),int(r['width']),r['split']].append(float(r['nll'])-float(r['ref']))
assert len(groups)==72 and all(len(v)==4 for v in groups.values())
for n,w in sorted(set((n,w) for n,w,_ in groups)):
    cells = [groups[n,w,s] for s in ('archive','*.py','README.md')]
    print(n,w,*(round(mean(v),6) for v in cells),round(max(abs(x) for v in cells for x in v),6))
