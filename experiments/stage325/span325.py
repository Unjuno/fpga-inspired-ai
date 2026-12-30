"""Vary time at coarse levels while retaining the exact Stage 321 partitions."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage321'))
from coarsen321 import Multi,SEEDS,run_search


def jobs():
    with (ROOT.parent/'stage321/groups.csv').open() as f:
        groups = list(csv.DictReader(f))
    for m in ('similar','distant'):
        for s in SEEDS:
            for span in (1,2,4,8):
                walk = Multi(m,s,span)
                walk.groups = {size:[int(r['mask']) for r in groups if r['method']==m
                                     and int(r['seed'])==s and int(r['width'])==size]
                               for size in (2,4)}
                yield (m+str(span),s),walk


if __name__=='__main__':
    run_search(ROOT,dict(jobs()))
