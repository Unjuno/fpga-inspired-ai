from pathlib import Path
from statistics import median
import csv
with Path(__file__).with_name('raw.csv').open() as f:
    data = list(csv.DictReader(f))
for mode in ('reference','greedy','full3'):
    for rate in ('100','300','500','600'):
        print(mode,rate,*(round(median(int(r['p95_ns']) for r in data
            if (r['mode'],r['rate'],r['policy'])==(mode,rate,p))/1e6,2)
            for p in ('one','two','four','eight','ready')))
