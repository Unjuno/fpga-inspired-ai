"""Paired internal timing ratios and selected logical register changes."""
from pathlib import Path
from statistics import median
import csv

ROOT = Path(__file__).resolve().parent.parent


def read(stage):
    with (ROOT/f'stage{stage}/raw.csv').open() as f:
        return list(csv.DictReader(f))


def report(rows):
    base = {(r['head'],r['placement']):float(r['mhz']) for r in rows if r['mode']=='decoded'}
    for mode in dict.fromkeys(r['mode'] for r in rows):
        group = [r for r in rows if r['mode']==mode]
        ratios = [float(r['mhz'])/base[r['head'],r['placement']] for r in group]
        first = [(3+int(r['latency']))/(9*ratio) for r,ratio in zip(group,ratios)]
        print(mode,len(group),*(round(median(float(r[k]) for r in group),3)
              for k in ('cells','regs','mhz','wires')),round(median(ratios),5),
              sum(x>1 for x in ratios),round(median(first),5),sum(x<1 for x in first))


if __name__=='__main__':
    report(read(472)+read(473))
    report(read(475))
    rows = read(476)
    for mode in dict.fromkeys(r['mode'] for r in rows):
        print(mode,*(sum(int(r[k]) for r in rows if r['mode']==mode)
                     for k in ('input_link','mac','extra','total')))
