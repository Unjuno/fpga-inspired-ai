import csv
from pathlib import Path
from statistics import median
with Path(__file__).with_name('raw.csv').open() as f:
    data = {(r['streams'],r['batch'],r['rep'],r['tile']):r for r in csv.DictReader(f)}
for n in ('1','2','4','8'):
    for tile in ('-1','0','16','32','48','96'):
        keys = [k for k in data if k[0]==n and k[-1]==tile]
        d = median(int(data[k]['decode_ns']) for k in keys)
        print(n,tile,round(d/1e6,3),round(32*int(n)*1e9/d),
              *(round(median(int(data[k[:-1]+(base,)]['decode_ns'])/int(data[k]['decode_ns']) for k in keys),3)
                for base in ('-1','0')))
