import csv
from pathlib import Path
from statistics import median
with Path(__file__).with_name('raw.csv').open() as f:
    data = list(csv.DictReader(f))
for load in ('light','steady','burst','backlog'):
    for cap in (8,16,32,64):
        rows = [r for r in data if r['load']==load and r['policy']=='ready8' and int(r['capacity'])==cap]
        print(load,cap,median(int(r['delayed']) for r in rows),*(round(median(int(r[k]) for r in rows)/1e6,2)
              for k in ('p95_external','p95_internal','p95_total')))
