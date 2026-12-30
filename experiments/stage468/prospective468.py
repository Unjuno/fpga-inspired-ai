"""Prospective replication rule test with fresh placement seeds."""
from pathlib import Path
import csv
import tempfile
import sys
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage466'))
from holdout466 import main


if __name__=='__main__':
    with (ROOT.parent/'stage467/raw.csv').open() as f:
        selected = {r['head'] for r in csv.DictReader(f)
                    if r['policy']=='median' and r['mode']=='spatial'}
    assert selected=={'116'}
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,(7,8,9))
    with (ROOT/'raw.csv').open() as f:
        rows = {(r['head'],r['placement'],r['mode']):r for r in csv.DictReader(f)}
    for name,heads in [('median',selected),('always',{'116','117','118'})]:
        for metric in ('mhz','cells','wires'):
            diff = [float(r[metric])-float(rows[h,p,'base'][metric]) if h in heads else 0
                    for (h,p,m),r in rows.items() if m=='spatial']
            print(name,metric,mean(diff),sum(v>0 for v in diff),sum(v<0 for v in diff))
