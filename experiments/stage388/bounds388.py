"""A sufficient pool for arbitrary early stops with eight live requests."""
import csv
from pathlib import Path
from random import Random
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage374'))
from pages374 import replay


def profiles(seed):
    rng=Random(seed)
    for name,caps in [('one',[32]+[4]*63),('four',[32]*4+[8]*60),
                      ('tiered',[32,24,16,16]+[6]*60),
                      ('uniform',[rng.randint(2,32) for _ in range(64)]),
                      ('bypass',[1]*59+[4,9,16,24,32])]:
        rng.shuffle(caps)
        yield name,caps


def bound(caps):
    return max(32,sum(sorted(((n+6)//8 for n in caps),reverse=True)[:8])*8)


def trials():
    for seed in range(32):
        for name,caps in profiles(seed):
            rng=Random(seed+388)
            for mode,lens in [('cap',caps),('early',[rng.randint(1,n) for n in caps])]:
                base=replay(lens,8,256,'grow')
                size=bound(caps)
                guarded=replay(lens,8,size,'grow')
                assert base[2]<=size
                yield seed,name,mode,size,base[0],base[2],guarded[0],guarded[1]


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed profile mode budget ticks peak guarded_ticks guarded_blocked'.split())
        w.writerows(trials())
