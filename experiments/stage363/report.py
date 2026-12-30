"""Compare wall speedup against serial on identical worker assignments."""
from pathlib import Path
import csv
from statistics import median
with Path(__file__).with_name('raw.csv').open() as f:
    rows = {(r['rep'],r['cpus'],r['path']):r for r in csv.DictReader(f)}
for n in ('1','2'):
    for mode in ('serial','pingpong','dual'):
        block = [v for (i,c,p),v in rows.items() if c==n and p==mode]
        ratios = [int(rows[r['rep'],n,'serial']['elapsed_ns'])/int(r['elapsed_ns']) for r in block]
        print(n,mode,round(median(ratios),3),sum(x>1 for x in ratios),
              *(round(median(int(r[k]) for r in block)/1e6,2) for k in ('elapsed_ns','first_ns','cpu_ns')))
