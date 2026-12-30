import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent


def read(n):
    with (ROOT/f'stage{n}/raw.csv').open() as f:
        return list(csv.DictReader(f))


model = read(497)
for d in ('1','2','4','8','16'):
    group = [r for r in model if r['depth']==d]
    print(d,*(median(int(r['cycles']) for r in group if r['profile']==p)
              for p in ('fast','fixed','jitter','tail')))
    routes = [r for r in read(499) if r['depth']==d]
    if routes:
        freq = median(float(r['mhz']) for r in routes)
        print('route',routes[0]['cells'],round(freq,2),
              *(round(median(int(r['cycles']) for r in group if r['profile']==p)/freq,2)
                for p in ('fast','fixed','jitter','tail')))
