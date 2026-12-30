"""Average prediction metrics by exact training overlap."""
from pathlib import Path
from statistics import mean
import csv

with (Path(__file__).resolve().parent/'raw.csv').open() as f:
    rows = list(csv.DictReader(f))
for d in ('329','364'):
    for g in ('bound','flat'):
        for p in ('net','mean'):
            print(d,g,p,end=' ')
            for k in ('all','repeat','new_target','unseen'):
                group = [r for r in rows if (r['domain'],r['gate'],r['path'],r['group'])==(d,g,p,k)]
                assert len(group)==6
                print(*(round(mean(float(r[x]) for r in group),4) for x in ('nll','acc')),end=' ')
            print()
