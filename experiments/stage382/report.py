import csv
from pathlib import Path
from statistics import median
ROOT=Path(__file__).resolve().parent.parent


def load(stage):
    with (ROOT/f'stage{stage}'/'raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    print(stage,len(rows),'flips',sum(int(r['flips']) for r in rows))
    return rows


def compare(rows,fields,reference,metric):
    def key(r):
        return tuple(r[k] for k in fields.split())
    baseline={key(r):metric(r) for r in rows if r['variant']==reference}
    for v in sorted({r['variant'] for r in rows}-{reference}):
        ratios=[metric(r)/baseline[key(r)] for r in rows if r['variant']==v]
        print(v,round(median(ratios),4),sum(x<1 for x in ratios),len(ratios),end='  ')
    print()


rows=load(382)
for profile in ('equal','spread','32'):
    group=[r for r in rows if r['profile']==profile]
    print(profile,'decode then with pack')
    for metric in (lambda r:int(r['ns']),lambda r:int(r['ns'])+int(r['pack_ns'])):
        compare(group,'block budget rep','indexed',metric)
rows=load(383)
for cap,stop in sorted(set((int(r['cap']),int(r['stop'])) for r in rows)):
    group=[r for r in rows if (int(r['cap']),int(r['stop']))==(cap,stop)]
    print(cap,stop,'decode then full vs unlimited then full vs indexed')
    for field,ref in [('decode_ns','unlimited'),('total_ns','unlimited'),('total_ns','indexed')]:
        compare(group,'seed block rep',ref,lambda r:int(r[field]))
