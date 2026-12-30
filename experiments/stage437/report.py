import csv
from pathlib import Path
from statistics import median
with (Path(__file__).resolve().parent/'raw.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==432
for width in ('8','16'):
    for name in ('all','short','long','uniform','stop','one','bypass'):
        g=[r for r in rows if r['width']==width and name in ('all',r['profile'])]
        base={(r['block'],r['rep'],r['profile']):int(r['total_ns']) for r in g if r['mode']=='original'}
        for mode in ('exact','switch'):
            vals=[int(r['total_ns'])/base[r['block'],r['rep'],r['profile']] for r in g if r['mode']==mode]
            print(width,name,mode,round(median(vals),3),sum(x<1 for x in vals),len(vals))
