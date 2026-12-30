import csv
from pathlib import Path
from statistics import median

def report(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    base = {(r['head'],r['placement']):r for r in rows if r['mode']=='base'}
    for mode in dict.fromkeys(r['mode'] for r in rows):
        group = [r for r in rows if r['mode']==mode]
        print(mode,len(group),end=' ')
        for name in ('cells','mhz','wires'):
            values = [float(r[name]) for r in group]
            diff = [x-float(base[r['head'],r['placement']][name]) for x,r in zip(values,group)]
            print(name,round(median(values),3),round(median(diff),3),sum(x>0 for x in diff),end=' | ')
        print()


if __name__=='__main__':
    report(Path(__file__).with_name('raw.csv'))
