"""Compare policy means, paired wins and the effect of phase length."""
from pathlib import Path
from statistics import mean
import csv

ROOT = Path(__file__).resolve().parent.parent
for n in (551,552,553):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    col = 'span' if n==553 else 'pair'
    groups = list(dict.fromkeys(r[col] for r in rows))
    def key(r):
        return r['pair'],r['seed'],r.get('placement'),r.get('span')
    def time(r):
        return int(r['cycles'])/100 if n==553 else float(r['us'])
    ref = {key(r):time(r) for r in rows if r['policy']=='once'}
    print(n,'mean wins losses',*groups)
    for m in dict.fromkeys(r['policy'] for r in rows):
        g = [r for r in rows if r['policy']==m]
        diff = [time(r)-ref[key(r)] for r in g]
        print(m,round(mean(map(time,g)),4),sum(x<0 for x in diff),sum(x>0 for x in diff),
              *(round(mean(time(r) for r in g if r[col]==k),3) for k in groups))
