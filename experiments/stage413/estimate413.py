"""Combine simulated occupancy with post-route timing under cycle-fixed delays."""
import csv
from pathlib import Path
from statistics import median
ROOT=Path(__file__).resolve().parent


def read(stage):
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open() as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    traces=read(410)
    assert len(traces)==384
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('stage depth order cells cycles mhz minimum_mhz us_at_median us_at_50'.split())
        for stage in (411,412,414):
            rows=read(stage)
            assert len(rows)==(18 if stage==411 else 9)
            for d in sorted(set(int(r['depth']) for r in rows)):
                routed=[r for r in rows if int(r['depth'])==d]
                freq=[float(r['mhz']) for r in routed]
                assert len(freq)==3
                for order in ('phase','mixed'):
                    cycles=median(int(r['cycles']) for r in traces if r['order']==order and int(r['depth'])==d)
                    w.writerow([stage,d,order,routed[0]['cells'],cycles,median(freq),min(freq),
                                cycles/median(freq),cycles/50 if min(freq)>=50 else ''])
