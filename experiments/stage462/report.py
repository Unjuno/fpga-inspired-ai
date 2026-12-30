from pathlib import Path
import csv

with Path(__file__).with_name('raw.csv').open() as f:
    rows = list(csv.DictReader(f))
for p in ('1','2','3'):
    for mode in ('prior','equal','sinks','wires'):
        group = [r for r in rows if r['policy']==mode and r['placement']==p]
        print(p,mode,*(sum(int(r[k]) for r in group) for k in ('changes','sinks','wires')))
