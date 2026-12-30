"""Median completion cycles and time at the median internal frequency."""
from pathlib import Path
import csv
from statistics import median

ROOT = Path(__file__).resolve().parent.parent


def read(n):
    with (ROOT/f'stage{n}/raw.csv').open() as f:
        return list(csv.DictReader(f))


for stage in (505,507):
    rows = read(stage)
    for depth,mode in dict.fromkeys((r['depth'],r['policy']) for r in rows):
        group = [r for r in rows if r['depth']==depth and r['policy']==mode]
        mhz = median(float(r['mhz']) for r in group)
        print(depth,mode,group[0]['cells'],group[0]['ram'],round(mhz,2),end=' ')
        for profile in ('jitter','tail'):
            if stage==505:
                trials = [r for r in read(503) if (r['depth'],r['policy'])==(depth,mode)]
            else:
                trials = [r for r in read(506) if r['limit']==mode]
            cycles = median(int(r['cycles']) for r in trials if r['profile']==profile)
            print(cycles,round(cycles/mhz,2),end=' ')
        print()
