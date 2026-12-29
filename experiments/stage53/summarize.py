from collections import defaultdict
from pathlib import Path
import csv

with Path(__file__).with_name('raw.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows)==144
jobs = defaultdict(list)
for r in rows:
    jobs[int(r['width']),int(r['bits']),int(r['limit']),int(r['adds'])].append(r)
assert len(jobs)==48
points = []
for (width,bits,limit,adds),scores in jobs.items():
    assert len({r['domain'] for r in scores})==3
    points.append((adds,max(float(r['kl']) for r in scores), width,bits,limit,
                   max(float(r['flips']) for r in scores)))
print('adds max_KL width bits limit max_flips')
best = float('inf')
for point in sorted(points):
    if point[1]<best:
        print(*point)
        best = point[1]
