from pathlib import Path
from statistics import median
import csv
with Path(__file__).with_name('raw.csv').open() as f:
    data = list(csv.DictReader(f))
for load in dict.fromkeys(r['load'] for r in data):
    for policy in ('fixed4','fixed8','ready4','ready8','wait8'):
        metrics = []
        for rep in range(5):
            block = [r for r in data if (r['load'],r['policy'],r['rep'])==(load,policy,str(rep))]
            delays = sorted(int(r['finish'])-int(r['arrival']) for r in block)
            metrics.append((median(delays)/1e6,delays[63]/1e6,67*32e9/int(block[-1]['finish']),
                            67/(int(block[-1]['group'])+1)))
        print(load,policy,*(round(median(v),2) for v in zip(*metrics)))
