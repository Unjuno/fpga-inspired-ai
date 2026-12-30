import csv
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parent.parent


def read(n):
    with (ROOT/f'stage{n}/raw.csv').open() as f:
        return list(csv.DictReader(f))


for n in (492,495):
    rows = read(n)
    for mode in dict.fromkeys(r['mode'] for r in rows):
        group = [r for r in rows if r['mode']==mode]
        print(n,mode,*(round(median(float(r[k]) for r in group),3) for k in ('cells','regs','mhz','wires')))
for pat in ('balanced','skew','rotate','probe'):
    for m in ('revise','lock'):
        group = [r for r in read(493) if r['pattern']==pat and r['mode']==m and r['flow']=='1']
        print(pat,m,sum(int(r['changed']) for r in group),mean(int(r['p95']) for r in group))
