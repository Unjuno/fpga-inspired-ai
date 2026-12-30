"""Print total transitions across traces and median route estimates."""
import csv
from pathlib import Path
from statistics import median

def read(stage):
    with (Path(__file__).resolve().parent.parent/f'stage{stage}/raw.csv').open() as f:
        return list(csv.DictReader(f))

totals = {}
for r in read(450)+read(452):
    k = r['mode'],r.get('scheme','plain')
    totals[k] = totals.get(k,0)+int(r.get('changes',r.get('data')))+int(r.get('flags',0))
for k,n in sorted(totals.items()):
    print(*k,n,round(100*(1-n/totals['binary','plain']),3))
routes = read(451)+read(453)
for mode in sorted({r['mode'] for r in routes}):
    group = [r for r in routes if r['mode']==mode]
    print(mode,median(int(r['cells']) for r in group),round(median(float(r['mhz']) for r in group),2))
