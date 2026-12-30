from pathlib import Path
import csv
with Path(__file__).with_name('raw.csv').open() as f:
    rows = list(csv.DictReader(f))
for r in rows:
    if r['path']!='kv' or r['selector']!='cross':
        continue
    base = next(a for a in rows if all(a[k]==r[k] for k in ('mode','phase','lanes','clock','path')) and a['selector']=='base')
    before,after = float(base['total_ns']),float(r['total_ns'])
    print(r['mode'],r['phase'],r['lanes'],r['clock'],round(100*float(base['selector_ns'])/before,4),
          round(100*(1-after/before),4),round(100*(1-after/float(r['dense_ns'])),3))
