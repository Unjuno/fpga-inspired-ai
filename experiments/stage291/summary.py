"""Separate calibration and transfer for integer thresholds."""
from pathlib import Path
from collections import defaultdict
import csv
stats = defaultdict(int)
with (Path(__file__).resolve().parent/'raw.csv').open() as f:
    for r in csv.DictReader(f):
        stats[r['policy'],r['mode'],int(r['input'].split('_')[0])<124] += int(r['skips'])
for p in dict.fromkeys(k[0] for k in stats):
    print(p,*[round(100*stats[p,m,early]/(32*3*(319 if early else 324)),2)
               for early in (True,False) for m in ('reference','greedy','full3')])
