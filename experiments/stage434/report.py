"""Aggregate useful lane work and matched latency ratios."""
import csv
from pathlib import Path
from statistics import median
ROOT=Path(__file__).resolve().parent.parent

for stage in (434,435):
    with (ROOT/f'stage{stage}'/'raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    print(stage,len(rows),sum(int(r['flips']) for r in rows))
    if not rows:
        continue
    base='pad' if stage==434 else 'original'
    field='ns' if stage==434 else 'total_ns'
    for width in sorted(set(int(r['width']) for r in rows)):
        sub=[r for r in rows if int(r['width'])==width]
        for profile in sorted(set(r['profile'] for r in sub)):
            g=[r for r in sub if r['profile']==profile]
            ref={(r['block'],r['rep']):int(r[field]) for r in g if r['mode']==base}
            values=[]
            for mode in ('round','exact','tile'):
                trials=[r for r in g if r['mode']==mode]
                ratios=[int(r[field])/ref[r['block'],r['rep']] for r in trials]
                values.append(round(median(ratios),3))
            if stage==434:
                issued={m:sum(int(r['issued']) for r in g if r['mode']==m) for m in (base,'round','exact')}
                values.extend(round(1-issued[m]/issued[base],3) for m in ('round','exact'))
            print(width,profile,*values)
