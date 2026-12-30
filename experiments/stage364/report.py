from pathlib import Path
import csv
from statistics import median
with Path(__file__).with_name('raw.csv').open() as f:
    data = {(r['seed'],r['mode'],r['streams'],r['path']):r for r in csv.DictReader(f)}
for n in ('1','4','8'):
    for p in ('direct','pingpong','dual'):
        keys = [k for k in data if k[2:]==(n,p)]
        times = [int(data[k]['elapsed_ns']) for k in keys]
        ratios = [int(data[k[:3]+('direct',)]['elapsed_ns'])/int(data[k]['elapsed_ns']) for k in keys]
        print(n,p,round(median(ratios),3),sum(x>1 for x in ratios),round(355*32e9/median(times)),
              *(sum(int(data[k][field]) for k in keys) for field in ('same_batch_flips','single_flips','tail_flips')))
