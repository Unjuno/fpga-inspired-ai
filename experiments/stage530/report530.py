"""Summarize placements separately from the memory seed sweep."""
from pathlib import Path
from statistics import median
import csv

ROOT = Path(__file__).resolve().parent.parent


def read(n):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        return list(csv.DictReader(f))


for n in (525,528,530):
    routes = read(n)
    for mode in dict.fromkeys(r['policy'] for r in routes):
        group = [r for r in routes if r['policy']==mode]
        assert len(group)==(3 if n==525 else 6)
        mhz = median(float(r['mhz']) for r in group)
        if n==530:
            runs,policy = read(529),mode
        elif mode in ('base','strict'):
            runs,policy = read(522),'3' if mode=='base' else 'strict'
        else:
            runs,policy = read(526),mode
        print(n,mode,group[0]['cells'],round(mhz,2),end=' ')
        for skew in ('even','0','1'):
            cycles = [int(r['cycles']) for r in runs if r['policy']==policy and r['skew']==skew]
            assert len(cycles)==16
            print(median(cycles),round(median(cycles)/mhz,2),end=' ')
        print()
