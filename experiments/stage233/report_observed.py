from pathlib import Path
from collections import defaultdict,Counter
import csv
totals = defaultdict(Counter)
with Path(__file__).with_name('raw.csv').open() as f:
    for r in csv.DictReader(f):
        totals[r['dataset'],r['mode']].update({k:int(r[k]) for k in ('tokens','baseline','accepted','cache_correct','hits','lost','correct','cycles')})
for key,r in totals.items():
    print(*key,f"{r['baseline']/r['tokens']:.2%}",f"{r['correct']/r['tokens']:.2%}",r['hits'],r['lost'],
          f"{r['cache_correct']/r['accepted']:.2%}",f"{1-r['cycles']/(3336*r['tokens']):.2%}")
