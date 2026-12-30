"""Offline sensitivity to process CPU cost, fitted exclusively on Stage 397."""
from pathlib import Path
from statistics import median
import csv
ROOT=Path(__file__).resolve().parent
ACTIONS=('bulk','q2','s2','q4','s4')


def groups(stage):
    items={}
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open() as f:
        for r in csv.DictReader(f):
            items.setdefault((r['block'],r['profile'],r['rep']),{})[r['action']]=r
    return list(items.values())


def cost(r,weight):
    return int(r['ns'])+weight*int(r['cpu_ns'])


def fit(train,weight):
    def winner(samples):
        return min(ACTIONS,key=lambda a:median(cost(g[a],weight)/cost(g['bulk'],weight) for g in samples))
    table={'global':winner(train)}
    for b in ('stop','light','wide','heavy'):
        table[b]=winner([g for g in train if g['bulk']['bucket']==b])
    return table


def main():
    train,test=groups(397),groups(398)
    assert len(train)==90 and len(test)==162
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('weight global stop light wide heavy cost_ratio latency_ratio cpu_ratio wins'.split())
        for weight in (0,0.25,0.5,1,2,4,8):
            table=fit(train,weight)
            pairs=[(g[table[g['bulk']['bucket']]],g[table['global']]) for g in test]
            ratios=[cost(a,weight)/cost(b,weight) for a,b in pairs]
            w.writerow([weight,*table.values(),median(ratios),
                        *(median(int(a[k])/int(b[k]) for a,b in pairs) for k in ('ns','cpu_ns')),
                        sum(r<1 for r in ratios)])
    for action in (*ACTIONS,'adaptive'):
        print(action,*(round(median(int(g[action][k])/int(g['bulk'][k]) for g in test),4)
                       for k in ('ns','first_ns','cpu_ns')))
    ref=fit(train,0)['global']
    for profile in ['all',*sorted({g['bulk']['profile'] for g in test})]:
        vals=[int(g['adaptive']['ns'])/int(g[ref]['ns']) for g in test
              if profile=='all' or g['bulk']['profile']==profile]
        print(profile,round(median(vals),4),sum(x<1 for x in vals),len(vals))


if __name__=='__main__':
    main()
