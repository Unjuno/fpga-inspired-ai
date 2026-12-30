from pathlib import Path
import csv
from statistics import median


def report(root,modes):
    parts = [(root/f'rows_{method}_{mode}.csv').read_text()
             for method in ('svd','direct') for mode in modes]
    assert all(len(p.splitlines())==3 for p in parts)
    path = root/'raw.csv'
    path.write_text('mode,method,route,cells,ram,MHz,text,negated,tie,rejected\n'+''.join(parts))
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for group in range(0,len(rows),3):
        r = rows[group]
        mhz = median(float(t['MHz']) for t in rows[group:group+3])
        print(r['method'],r['mode'],r['cells'],r['ram'],round(mhz,2),
              *[round(int(r[k])/24/mhz,2) for k in ('text','negated')],r['rejected'])


if __name__=='__main__':
    report(Path(__file__).resolve().parent,['full','compare'])
