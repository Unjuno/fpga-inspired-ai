from pathlib import Path
from statistics import median
import csv
import sys
n = sys.argv[1] if len(sys.argv)>1 else '348'
with (Path(__file__).resolve().parent.parent/f'stage{n}/raw.csv').open() as f:
    data = {(r['mode'],r['input'],r['window'],r['rep'],r['width']):r for r in csv.DictReader(f)}
for w in dict.fromkeys(k[-1] for k in data):
    keys = [k for k in data if k[-1]==w]
    times = [int(data[k]['elapsed_ns']) for k in keys]
    print(w,len(keys),round(median(times)/1e6,3),
          round(median(int(data[k]['head_ns']) for k in keys)/1e6,3),
          round(median(int(data[k[:-1]+('0',)]['elapsed_ns'])/int(data[k]['elapsed_ns']) for k in keys),3),
          sum(int(data[k]['flips']) for k in keys))
