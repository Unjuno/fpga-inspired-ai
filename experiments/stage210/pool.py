from pathlib import Path
from collections import Counter,defaultdict
import csv
ROOT = Path(__file__).resolve().parent


def pool(root,keys,n):
    parts = [(root/f'rows_{s}.csv').read_text() for s in (116,117,118)]
    assert all(len(p.splitlines())==n for p in parts)
    path = root/'raw.csv'
    fields = ['tokens','baseline','taken','hits','lost','correct','flips']
    path.write_text(','.join(['seed','dataset',*keys,*fields])+'\n'+''.join(parts))
    groups = defaultdict(Counter)
    with path.open() as f:
        for r in csv.DictReader(f):
            groups[tuple(r[k] for k in keys if k!='ratio')].update({k:int(r[k]) for k in fields})
    for key,r in groups.items():
        print(*key,r['taken'],r['hits'],r['lost'],r['correct']-r['baseline'],r['flips'])


if __name__=='__main__':
    pool(ROOT,['method','policy','bits'],28)
