"""Joint results for six predicted tradeoffs."""
from pathlib import Path
import csv
from statistics import median
root = Path(__file__).resolve().parent.parent


def load(n):
    with (root/f'stage{n}/raw.csv').open() as f:
        return list(csv.DictReader(f))


tests,routes = load(333),load(332)
for p in sorted({r['policy'] for r in tests}):
    rows = [r for r in tests if r['policy']==p]
    runs = [r for r in routes if r['mode']==p]
    assert len(rows)==1107 and len(runs)==3
    print(p,runs[0]['cells'],median(int(r['wires']) for r in runs),
          round(median(float(r['MHz']) for r in runs),2),
          *(sum(int(r[k]) for r in rows) for k in ('skips','cost')))
