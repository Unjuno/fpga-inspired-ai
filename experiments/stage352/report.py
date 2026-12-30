from pathlib import Path
from statistics import median
import csv
with Path(__file__).with_name('raw.csv').open() as f:
    rows = list(csv.DictReader(f))
for group in ('reference','greedy','full3','torch','fused','all'):
    a = [r for r in rows if group in (r['mode'],r['first'],'all')]
    print(group,len(a),*(round(median(int(r[k]) for r in a)/1e6,3) for k in ('torch_ns','fused_ns')),
          round(median(int(r['torch_ns'])/int(r['fused_ns']) for r in a),3),
          sum(int(r['flips']) for r in a),sum(r['first_flip']!='-1' for r in a))
