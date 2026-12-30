"""Median full-archive time and paired speed ratios for the two interfaces."""
from pathlib import Path
from statistics import median
import csv

ROOT = Path(__file__).resolve().parent.parent
for n in (575,577):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    keys = ('full','sparse') if n==575 else ('expanded_ns','streamed_ns','guard_ns')
    for pol,d in dict.fromkeys((r['policy'],r['domain']) for r in rows):
        g = [r for r in rows if r['policy']==pol and r['domain']==d]
        assert len(g)==len(keys)
        print(n,pol,d,*(round(median(int(r[k]) for r in g)/1e6,2) for k in keys),
              *(round(median(int(r[k])/int(r[keys[-1]]) for r in g),3) for k in keys[:-1]))
