from pathlib import Path
from statistics import median
import csv
import sys


def collect(root,fields,n):
    parts = [(root/f'rows_{m}.csv').read_text() for m in ('svd','direct')]
    assert all(len(p.splitlines())==n for p in parts)
    path = root/'raw.csv'
    path.write_text(fields+'\n'+''.join(parts))
    with path.open() as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    root = Path(__file__).resolve().parent.parent/f'stage{int(sys.argv[1])}'
    joint = root.name!='stage206'
    fields = 'method,route,cells,ram,MHz,vectors,'+('text,negated,tie,changed' if joint else 'mult,cycles')
    rows = collect(root,fields,3)
    for method in ('svd','direct'):
        runs = [r for r in rows if r['method']==method]
        r = runs[0]
        freq = median(float(t['MHz']) for t in runs)
        print(method,r['cells'],r['ram'],round(freq,2))
        if joint:
            print(r['changed'],*[round(int(r[k])/24/freq,2) for k in ('text','negated')])
