from pathlib import Path
import csv
from statistics import median
with Path(__file__).with_name('raw.csv').open() as f:
    data = {(r['mode'],r['input'],r['window'],r['rep'],r['path']):int(r['elapsed_ns']) for r in csv.DictReader(f)}
for mode in ('reference','greedy','full3','all'):
    for p in ('0','split','fused','skip'):
        keys = [k for k in data if k[-1]==p and mode in ('all',k[0])]
        print(mode,p,round(median(data[k] for k in keys)/1e6,3),
              *(round(median(data[k[:-1]+(q,)]/data[k] for k in keys),4) for q in ('0','split','fused')))
