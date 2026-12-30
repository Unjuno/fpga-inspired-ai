"""Pair frequency and occupancy with matching standalone or integrated boundaries."""
from pathlib import Path
import csv
from statistics import median
ROOT=Path(__file__).resolve().parent


def read(stage):
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open() as f:
        return list(csv.DictReader(f))


def routes(stage,slots):
    chosen=[]
    for r in read(stage):
        if stage==417 and r['policy']!='banks':
            continue
        capacity=int(r['depth'])*6 if stage==418 else int(r['slots'])
        if capacity==slots:
            chosen.append(r)
    assert len(chosen)==3
    return chosen


if __name__=='__main__':
    data=read(416)
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('stage slots order cells mhz min_mhz cycles stalls us us50'.split())
        for stage in (417,422,423,418,425):
            storage='banks' if stage in (417,418) else 'shared'
            for slots in (12,24):
                routed=routes(stage,slots)
                freq=[float(r['mhz']) for r in routed]
                for order in ('phase','mixed'):
                    g=[r for r in data if r['order']==order and 6*int(r['depth'])==slots
                       and r['storage']==storage and r['priority']=='rr']
                    assert len(g)==32
                    cycles=median(int(r['cycles']) for r in g)
                    stalls=median(int(r['stalls']) for r in g)
                    w.writerow([stage,slots,order,routed[0]['cells'],median(freq),min(freq),cycles,
                                stalls,cycles/median(freq),cycles/50 if min(freq)>=50 else ''])
