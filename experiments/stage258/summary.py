"""Sum actual path choices and project head clocks per arm."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
totals = defaultdict(Counter)
with (Path(__file__).resolve().parent/'raw.csv').open() as f:
    for r in csv.DictReader(f):
        totals[r['depth']].update({key:int(value) for key,value in list(r.items())[4:]})
for depth,r in totals.items():
    print(depth,dict(r))
    for prefix in ('','ctx_'):
        print(prefix,3336*r[prefix+'full']+408*r[prefix+'pair'])
