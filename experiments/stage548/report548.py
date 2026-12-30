"""Compare time, restoration and grandfathered requests."""
from pathlib import Path
import csv
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
for n in (546,547,548):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for m in dict.fromkeys(r['policy'] for r in rows):
        g = [r for r in rows if r['policy']==m]
        if n==547:
            print(n,m,g[0]['cells'],g[0]['regs'],round(median(float(r['mhz']) for r in g),2))
            continue
        assert len(g)==(192 if n==546 else 1152)
        print(n,m,round(mean(float(r['us']) for r in g),4),
              *(sum(int(r[x]) for r in g) for x in ('closed','stalled','exceptions')),
              *(round(mean(float(r['us']) for r in g if r['tail_ns']==str(t)),3)
                for t in (320,640,960,1280)))
