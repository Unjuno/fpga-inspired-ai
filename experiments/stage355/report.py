from pathlib import Path
from statistics import median
import csv
with Path(__file__).with_name('raw.csv').open() as f:
    data = {(r['streams'],r['start'],r['mode'],r['tile']):r for r in csv.DictReader(f)}
for n in ('1','2','4','8'):
    for mode in ('reference','greedy','full3','all'):
        keys = [k for k in data if k[0]==n and int(k[-1])>0 and mode in (k[2],'all')]
        def ratio(field,base):
            return round(median(int(data[k[:-1]+(base,)][field])/int(data[k][field]) for k in keys),3)
        elapsed = median(int(data[k]['elapsed_ns']) for k in keys)
        print(n,mode,keys[0][-1],ratio('decode_ns','-1'),ratio('decode_ns','0'),ratio('elapsed_ns','-1'),
              round(elapsed/1e6,3),round(32*int(n)*1e9/elapsed),sum(int(data[k]['single_flips']) for k in keys))
