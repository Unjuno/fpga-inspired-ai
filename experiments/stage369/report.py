from pathlib import Path
from statistics import median
import csv
with Path(__file__).with_name('raw.csv').open() as f:
    data = list(csv.DictReader(f))
for load in dict.fromkeys(r['load'] for r in data):
    for policy in ('fixed4','ready8','cap4','pad4'):
        metrics = []
        for rep in range(8):
            block = [r for r in data if (r['load'],r['policy'],r['rep'])==(load,policy,str(rep))]
            delays = sorted(int(r['finish'])-int(r['arrival']) for r in block)
            metrics.append((median(delays)/1e6,delays[61]/1e6,65*32e9/int(block[-1]['finish']),
                            65/(int(block[-1]['group'])+1)))
        print(load,policy,*(round(median(v),2) for v in zip(*metrics)))
