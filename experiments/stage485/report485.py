from pathlib import Path
from collections import defaultdict
from statistics import median
import csv


def report(stage):
    groups = defaultdict(list)
    with (Path(__file__).resolve().parent.parent/f'stage{stage}/raw.csv').open() as f:
        for r in csv.DictReader(f):
            groups[r['mode'],r['depth']].append(r)
    for key,rows in groups.items():
        print(*key,len(rows),*(round(median(float(r[k]) for r in rows),2)
              for k in ('cells','ram','mhz','cycles')),
              round(median(int(r['cycles'])/float(r['mhz']) for r in rows),2))


if __name__=='__main__':
    for stage in (482,483,485):
        report(stage)
