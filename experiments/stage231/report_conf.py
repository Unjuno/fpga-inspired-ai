from pathlib import Path
from statistics import median
import csv
ROOT = Path(__file__).resolve().parent
parts = [(ROOT/f'rows_{mode}.csv').read_text() for mode in ('global','local','frozen_global','frozen_local')]
assert all(len(p.splitlines())==3 for p in parts)
path = ROOT/'raw.csv'
path.write_text('mode,route,cells,ram,MHz,n124,accepted124,hits124,n112,accepted112,hits112\n'+''.join(parts))
with path.open() as f:
    rows = list(csv.DictReader(f))
for i in range(0,len(rows),3):
    r = rows[i]
    print(r['mode'],r['cells'],r['ram'],round(median(float(t['MHz']) for t in rows[i:i+3]),2),
          r['accepted124'],r['hits124'],r['accepted112'],r['hits112'])
