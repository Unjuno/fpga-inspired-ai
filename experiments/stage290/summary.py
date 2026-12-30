from pathlib import Path
import csv
from collections import defaultdict
scores = defaultdict(dict)
with (Path(__file__).resolve().parent/'raw.csv').open() as f:
    for r in csv.DictReader(f):
        scores[r['policy']][r['dataset'],r['mode']] = round(100*(1-int(r['total'])/int(r['baseline'])),2)
for k,v in scores.items():
    print(k,*[v[d,m] for d in ('earlier','newer') for m in ('reference','greedy','full3')])
