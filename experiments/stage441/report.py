import csv
from pathlib import Path
from statistics import median
ROOT=Path(__file__).resolve().parent.parent


def load(stage):
    with (ROOT/f'stage{stage}'/'raw.csv').open() as f:
        return list(csv.DictReader(f))


def summary(rows,keys):
    def key(r):
        return tuple(r[k] for k in keys.split())
    ref={key(r):int(r['ns']) for r in rows if r['mode']=='base'}
    for m in dict.fromkeys(r['mode'] for r in rows):
        g=[r for r in rows if r['mode']==m]
        print(m,round(median(int(r['ns'])/ref[key(r)] for r in g),3),end=' ')
    print()


if __name__=='__main__':
    fixed=load(439)
    live=load(440)
    for m in dict.fromkeys(r['mode'] for r in fixed):
        g=[r for r in fixed if r['mode']==m]
        h=[r for r in live if r['mode']==m and r['rep']=='0']
        print(m,round(1-sum(int(r['kept_macs']) for r in g)/(6144*1536),5),
              sum(int(r['flips']) for r in g),sum(int(r['flips']) for r in h),
              sum(int(r['first'])<32 for r in h))
    summary(live,'seed window rep')
    for score in ('0','1'):
        summary([r for r in load(441) if r['score']==score],'seed block rep')
    for stage,keys in [(443,'seed block rep'),(444,'seed window rep')]:
        rows=load(stage)
        summary(rows,keys)
        for mode in dict.fromkeys(r['mode'] for r in rows):
            g=[r for r in rows if r['mode']==mode and r['rep']=='0']
            print(stage,mode,sum(int(r['certified']) for r in g),sum(int(r['flips']) for r in g))
