from pathlib import Path
import csv
from statistics import mean

with Path(__file__).with_name('raw.csv').open() as f:
    rows = list(csv.DictReader(f))
for pattern in ('balanced','skew','rotate','probe'):
    for r,m in [(4,'rr'),(0,'rr'),(1,'rr'),(2,'rr'),(1,'long'),(1,'cap3'),(1,'old')]:
        g = [x for x in rows if x['pattern']==pattern and int(x['reserve'])==r and x['mode']==m]
        print(pattern,r,m,round(mean(int(x['cycles']) for x in g),1),
              round(sum(int(x['wait_sum']) for x in g)/sum(int(x['jobs']) for x in g),1),
              int(sum(int(x['stalls']) for x in g)/4),max(int(x['max_skip']) for x in g),
              *(round(mean(int(x['p95']) for x in g if int(x['flow'])==i),1) for i in (0,1)))
