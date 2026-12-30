import csv
from pathlib import Path
from collections import Counter,defaultdict
stats = defaultdict(Counter)
with (Path(__file__).resolve().parent/'raw.csv').open() as f:
    for r in csv.DictReader(f):
        stats[r['plan']].update({k:int(v) for k,v in r.items() if k not in ('seed','dataset','plan')})
for plan,r in stats.items():
    t = r['tokens']
    print(plan,round(100*r['skips']/t,2),round(r['candidates']/t,2),
          round(r['checks']/t,2),round(100*(1-r['words']/(2944*t)),2))
