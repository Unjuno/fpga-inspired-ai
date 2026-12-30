import csv
from collections import defaultdict
from pathlib import Path

totals = defaultdict(list)
with Path(__file__).with_name('raw.csv').open() as f:
    for r in csv.DictReader(f):
        totals[r['mode'],r['order'],r['step']].append(r)
for key,rows in totals.items():
    assert len(rows)==6
    print(*key,f"{sum(int(r['macs']) for r in rows)/(5208*sum(int(r['tokens']) for r in rows)):.2%}")
