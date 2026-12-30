"""Pool equally weighted placement and delay trials within each condition."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import csv
import sys

ROOT = Path(__file__).resolve().parent.parent
for n in map(int,sys.argv[1:]):
    groups = defaultdict(list)
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        for r in csv.DictReader(f):
            label = r['mhz'] if r['placement']=='0' else 'route'
            groups[r['tail_ns'],label,r['policy'],r['skew']].append(float(r['us']))
    for t,h,m in dict.fromkeys(k[:3] for k in groups):
        values = [groups[t,h,m,k] for k in ('even','0','1')]
        assert all(len(v)==(96 if h=='route' else 16) for v in values)
        print(n,t,h,m,*(round(median(v),3) for v in values))
