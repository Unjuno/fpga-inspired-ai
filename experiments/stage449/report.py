"""Aggregate the trace counts and the independent placement runs."""
import csv
from pathlib import Path
from statistics import median

def read(stage):
    with (Path(__file__).resolve().parent.parent/f'stage{stage}/raw.csv').open() as f:
        return list(csv.DictReader(f))

baseline=sum(int(v) for r in read(445) if r["mode"]=="dense" for k,v in r.items() if k.endswith("_bits"))
for stage in (445,447,448):
    rows=read(stage)
    for key in sorted({(r.get('order',''),r['mode']) for r in rows}):
        group=[r for r in rows if (r.get('order',''),r['mode'])==key]
        total=sum(int(v) for r in group for k,v in r.items() if k.endswith('_bits'))
        print(stage,*key,total,f'{100*(1-total/baseline):.3f}% fewer')

for stage,field in [(446,'mode'),(449,'variant')]:
    rows=read(stage)
    for variant in sorted({r[field] for r in rows}):
        group=[r for r in rows if r[field]==variant]
        print(stage,variant,median(int(r['cells']) for r in group),
              round(median(float(r['mhz']) for r in group),3))
