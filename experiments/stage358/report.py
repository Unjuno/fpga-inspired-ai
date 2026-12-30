import csv
from statistics import median,quantiles
from pathlib import Path
with Path(__file__).with_name('raw.csv').open() as f:
    data = list(csv.DictReader(f))
for n in ("perf_counter_ns","thread_time_ns"):
    for tile in (16,32,48,96):
        block = [r for r in data if r['clock']==n and int(r['tile'])==tile]
        ratios = [int(r['separate_ns'])/int(r['shared_ns']) for r in block]
        print(n,tile,[round(v,3) for v in quantiles(ratios,n=4)],sum(x>1 for x in ratios))
