from pathlib import Path
from statistics import median
import csv
ROOT=Path(__file__).resolve().parent.parent


def load(stage):
    with (ROOT/f'stage{stage}'/'raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    print(stage,len(rows),'flips',sum(int(r.get('flips',0)) for r in rows))
    return rows


def ratio(rows,field,ref,keys,metric):
    def key(r):
        return tuple(r[k] for k in keys.split())
    base={key(r):int(r[metric]) for r in rows if r[field]==ref}
    for value in sorted(set(r[field] for r in rows)):
        vals=[int(r[metric])/base[key(r)] for r in rows if r[field]==value]
        print(value,round(median(vals),4),sum(x<1 for x in vals),len(vals))


rows=load(388)
for p in sorted(set(r['profile'] for r in rows)):
    g=[r for r in rows if r['profile']==p]
    print(p,min(int(r['budget']) for r in g),max(int(r['budget']) for r in g),max(int(r['peak']) for r in g))
rows=load(389)
ratio(rows,'policy','max','seed block profile stop rep','ns')
print('fixed blocked cases',sum(int(r['blocked'])>0 for r in rows if r['policy']=='fixed' and r['rep']=='0'))
for stage,field in [(390,'policy'),(391,'width')]:
    rows=load(stage)
    for v in sorted(set(r[field] for r in rows)):
        group=[r for r in rows if r[field]==v]
        print(v,median(int(r['peak']) for r in group),median(int(r['peak'])-int(r['start']) for r in group),
              sum(r['mid_peak']==r['peak'] for r in group))
rows=load(392)
print('max differences',*[max(int(r[k]) for r in rows) for k in ('prefix_words','y_words','trace_words')])
for metric in ('pre_ns','total_ns'):
    print(metric)
    ratio(rows,'width','64','seed block profile rep',metric)
