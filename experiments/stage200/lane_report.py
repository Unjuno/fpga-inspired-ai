from pathlib import Path
import csv
import statistics


def report(root,modes):
    parts = [(root/f'rows_{mode}.csv').read_text() for mode in modes]
    assert all(len(p.splitlines())==6 for p in parts)
    path = root/'raw.csv'
    path.write_text('mode,method,route,cells,MHz,text,negated,tie,rejected\n'+''.join(parts))
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for mode in modes:
        group = [r for r in rows if r['mode']==mode]
        mhz = statistics.median(float(r['MHz']) for r in group)
        print(mode,group[0]['cells'],round(mhz,2),*[round(int(r[k])/24/mhz,2) for k in ('text','negated') for r in group[:2]])


if __name__=='__main__':
    report(Path(__file__).resolve().parent,['full','add','compare','coarse'])
