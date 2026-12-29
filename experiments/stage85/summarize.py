from collections import defaultdict
from pathlib import Path
import csv

with Path(__file__).with_name('raw.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows)==544
groups = defaultdict(lambda:[0,0.,0])
for r in rows:
    stats = groups[r['kind'],r['seed'],r['kb']]
    n = int(r['tokens'])
    stats[0] += n
    stats[1] += n*float(r['kl'])
    stats[2] += int(r['flips'])
for key,(n,kl,flips) in sorted(groups.items()):
    print(*key,n,kl/n,flips)
