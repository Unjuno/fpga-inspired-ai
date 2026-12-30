"""Median paired ratios to the flattened Stage 574/576 paths."""
from pathlib import Path
from statistics import median
import csv
import sys

ROOT = Path(__file__).resolve().parent.parent
for n in map(int,sys.argv[1:]):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    key = 'batch' if n==580 else 'policy'
    metrics = [k for k in rows[0] if k.endswith('_ns') and k!='flat_ns']
    print(n,key,'domain',*metrics)
    for mode,domain in dict.fromkeys((r[key],r['domain']) for r in rows):
        g = [r for r in rows if (r[key],r['domain'])==(mode,domain)]
        assert len(g)==(3 if n==580 else 4)
        print(mode,domain,*(round(median(int(r['flat_ns'])/int(r[k]) for r in g),3)
                            for k in metrics))
