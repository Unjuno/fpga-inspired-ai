"""Print median batch time and release frequency under each latency."""
from pathlib import Path
from statistics import median, mean
import csv

ROOT = Path(__file__).resolve().parent.parent


def read(n):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        return list(csv.DictReader(f))


for n in (535,536,537,540):
    rows = read(n)
    for m in dict.fromkeys(r['policy'] for r in rows):
        g = [r for r in rows if r['policy']==m]
        if n==536:
            print(n,m,g[0]['cells'],g[0]['regs'],round(median(float(r['mhz']) for r in g),2))
            continue
        assert len(g)==(192 if n in (535,540) else 1152)
        print(n,m,round(mean(float(r['us']) for r in g),3),end=' ')
        for t in (320,640,960,1280):
            a = [r for r in g if int(r['tail_ns'])==t]
            print(round(median(float(r['us']) for r in a),3),
                  sum(int(r['released'])>0 for r in a),end=' ')
        print()
