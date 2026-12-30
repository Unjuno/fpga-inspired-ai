from pathlib import Path
import csv
from statistics import median
ROOT = Path(__file__).resolve().parent
parts = []
for method in ('svd','direct'):
    for policy in ('lut4','lut2'):
        part = (ROOT/f'rows_{method}_{policy}.csv').read_text()
        assert len(part.splitlines())==3
        parts.append(part.replace(method+'_'+policy+',',method+','))
path = ROOT/'raw.csv'
path.write_text('method,route,cells,ram,MHz,policy,vectors,text,negated,tie,changed\n'+''.join(parts))
with path.open() as f:
    rows = list(csv.DictReader(f))
for i in range(0,len(rows),3):
    r = rows[i]
    mhz = median(float(t['MHz']) for t in rows[i:i+3])
    print(r['method'],r['policy'],r['cells'],r['ram'],round(mhz,2),
          round(int(r['text'])/24/mhz,2),round(int(r['negated'])/24/mhz,2),r['changed'])
