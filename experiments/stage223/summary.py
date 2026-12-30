from pathlib import Path
from collections import defaultdict,Counter
import csv
totals = defaultdict(Counter)
with Path(__file__).with_name('raw.csv').open() as f:
    for r in csv.DictReader(f):
        totals[r['mode']].update({k:int(r[k]) for k in ('tokens','correct','prefix','hits','overrides','unique','repeat4','longest_run')})
for key,r in totals.items():
    assert r['tokens']==72*32
    print(key,r['correct'],r['prefix'],r['hits'],r['overrides'],*[round(r[k]/72,2) for k in ('unique','repeat4','longest_run')])
