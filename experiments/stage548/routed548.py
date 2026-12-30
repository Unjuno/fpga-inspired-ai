"""Measure adaptive controls on new seeds at individual placement clocks."""
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage546'))
from recover546 import write, TAILS, SKEWS


def routes():
    for n in (536,547):
        with (ROOT.parent/f'stage{n}'/'raw.csv').open() as f:
            for r in csv.DictReader(f):
                if n==536 and r['policy']!='16':
                    continue
                m = 'once' if n==536 else r['policy']
                yield m,int(r['placement']),float(r['mhz'])


if __name__=='__main__':
    clocks = list(routes())
    assert len(clocks)==30
    write(ROOT,((m,p,h,t,k,s) for m,p,h in clocks for t in TAILS
                for k in SKEWS for s in range(123,139)))
