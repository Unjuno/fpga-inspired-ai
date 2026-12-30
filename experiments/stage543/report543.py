"""Summarize batch time, release before first pop and paired cycle differences."""
from pathlib import Path
from statistics import mean, median
import csv
import sys

ROOT = Path(__file__).resolve().parent.parent
for n in map(int,sys.argv[1:]):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for m in dict.fromkeys(r['policy'] for r in rows):
        g = [r for r in rows if r['policy']==m]
        if n==542:
            print(m,g[0]['cells'],g[0]['regs'],round(median(float(r['mhz']) for r in g),2))
            continue
        for z in ('0','1'):
            a = [r for r in g if r['stress']==z]
            assert len(a)==(192 if n==541 else 576)
            early = sum(0<int(r['released'])<int(r['pop']) for r in a)
            print(n,m,z,round(mean(float(r['us']) for r in a),4),early,end=' ')
            if n==541:
                ref = 'reset'+m.lstrip('abcdefghijklmnopqrstuvwxyz')
                control = {(r['tail_ns'],r['skew'],r['seed']):int(r['cycles']) for r in rows
                           if r['stress']==z and r['policy']==ref}
                delta = [int(r['cycles'])-control[r['tail_ns'],r['skew'],r['seed']] for r in a]
                print(sum(v<0 for v in delta),sum(v>0 for v in delta),end='')
            print()
