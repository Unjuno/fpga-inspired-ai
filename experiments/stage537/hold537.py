"""Evaluate new word patterns at each internal clock with deadline noise."""
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
for n in (535,536):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from sweep535 import write, trial, STATIC, TAILS, SKEWS
from watch536 import design, MODES
from time531 import routes as fixed


def routes():
    rows = [r for r in fixed() if r[0] in STATIC]
    with (ROOT.parent/'stage536'/'raw.csv').open() as f:
        rows.extend((r['policy'],int(r['placement']),float(r['mhz'])) for r in csv.DictReader(f))
    assert len(rows)==42
    return rows


if __name__=='__main__':
    write(ROOT,((m,p,h,t,k,s,4) for m,p,h in routes() for t in TAILS
                for k in SKEWS for s in range(99,115)))
