"""Repeat startup trials on fresh seeds with per-placement internal clocks."""
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage541'))
from start541 import write, ALL, TAILS, SKEWS


def routes():
    for n in (536,542):
        with (ROOT.parent/f'stage{n}'/'raw.csv').open() as f:
            for r in csv.DictReader(f):
                m = ('reset' if n==536 else '')+r['policy']
                if m in ALL:
                    yield m,int(r['placement']),float(r['mhz'])


if __name__=='__main__':
    clocks = list(routes())
    assert len(clocks)==36
    write(ROOT,((m,p,h,t,k,s,z) for m,p,h in clocks for t in TAILS
                for k in SKEWS for s in range(115,123) for z in (0,1)))
