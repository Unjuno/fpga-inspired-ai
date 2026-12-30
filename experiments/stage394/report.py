import csv
from pathlib import Path
from statistics import median
ROOT=Path(__file__).resolve().parent.parent


def load(stage):
    with (ROOT/f'stage{stage}'/'raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    print(stage,len(rows),'ID mismatches',sum(int(r['flips']) for r in rows))
    return rows


rows=load(394)
for profile in sorted(set(r['profile'] for r in rows)):
    g=[r for r in rows if r['profile']==profile]
    base={(r['block'],r['rep']):r for r in g if r['policy']=='bulk'}
    print(profile,end=' ')
    for p in ('serial','pingpong','dual'):
        sub=[r for r in g if r['policy']==p]
        def ratio(k):
            return median(int(r[k])/int(base[r['block'],r['rep']][k]) for r in sub)
        print(p,round(ratio('total_ns'),3),round(ratio('first_ns'),3),
              round(median(int(r['overlap_ns'])/int(r['total_ns']) for r in sub),3),end=' ')
    print()
for p in ('bulk','serial','pingpong','dual'):
    print(p,sum(int(r['ticks']) for r in rows if r['policy']==p and r['rep']=='0'))
rows=load(395)
for profile in sorted(set(r['profile'] for r in rows)):
    g=[r for r in rows if r['profile']==profile]
    base={(r['block'],r['rep']):int(r['total_ns']) for r in g if r['order']=='fifo' and r['width']=='16'}
    for width in ('8','16','32'):
        for order in ('fifo','sorted'):
            sub=[r for r in g if r['order']==order and r['width']==width]
            print(profile,width,order,sum(int(r['ticks']) for r in sub if r['rep']=='0'),
                  round(median(int(r['total_ns'])/base[r['block'],r['rep']] for r in sub),3))
rows=load(396)
for width in ('8','16'):
    g=[r for r in rows if r['width']==width]
    base={(r['block'],r['profile'],r['rep']):r for r in g if r['policy']=='dual'}
    for p in ('stripe','queue'):
        for field in ('total_ns','first_ns'):
            vals=[int(r[field])/int(base[r['block'],r['profile'],r['rep']][field]) for r in g if r['policy']==p]
            print(width,p,field,round(median(vals),3),sum(x<1 for x in vals),len(vals))
