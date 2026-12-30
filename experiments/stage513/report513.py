"""Compare per-flow and interleaved execution at matched memory delays."""
from pathlib import Path
from statistics import median
import csv

ROOT = Path(__file__).resolve().parent.parent


def read(n,name='raw'):
    with (ROOT/f'stage{n}'/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


models = read(509)+read(512,'model')
routes = read(511)+read(513)
for depth,mode in dict.fromkeys((r['depth'],r['policy']) for r in models):
    group = [r for r in routes if (r['depth'],r['policy'])==(depth,mode)]
    assert len(group)==3
    mhz = median(float(r["mhz"]) for r in group)
    print(depth,mode,group[0]['cells'],round(mhz,2),end=' ')
    for p in ('jitter','tail'):
        runs = [r for r in models if (r['profile'],r['depth'],r['policy'])==(p,depth,mode)]
        cycles = median(int(r['cycles']) for r in runs)
        print(cycles,round(cycles/mhz,2),end=' ')
    print()
