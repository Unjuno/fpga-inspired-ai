"""Seed means for NLL, accuracy and theoretically avoidable neural calls."""
from pathlib import Path
from statistics import mean
import csv

ROOT = Path(__file__).resolve().parent.parent
for n in range(562,566):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for policy,kind in dict.fromkeys((r['policy'],r['address']) for r in rows):
        print(n,policy,kind,end=' ')
        for d in ('329','364'):
            g = [r for r in rows if (r['policy'],r['address'],r['domain'])==(policy,kind,d)]
            assert len(g)==6
            print(*(round(mean(float(r[x]) for r in g),4) for x in ('nll','acc')),
                  round(mean(int(r['skip'])/int(r['n']) for r in g),3),end=' ')
        print()
