from pathlib import Path
from statistics import median
import csv
ROOT = Path(__file__).resolve().parent
parts = [(ROOT/f'rows_{mode}.csv').read_text() for mode in ('base','direct')]
assert all(len(p.splitlines())==3 for p in parts)
path = ROOT/'raw.csv'
path.write_text('mode,route,cells,ram,MHz,tokens,cycles,matches,before,after\n'+''.join(parts))
with path.open() as f:
    runs = list(csv.DictReader(f))
for i in (0,3):
    row = runs[i]
    mhz = median(float(r['MHz']) for r in runs[i:i+3])
    print(row,round(mhz,2),round(int(row['cycles'])/int(row['tokens'])/mhz,2))
