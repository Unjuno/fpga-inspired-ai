import csv
from statistics import median
from pathlib import Path
with Path(__file__).with_name('raw.csv').open() as f:
    data = list(csv.DictReader(f))
for n in (1,2,4,8):
    for tile in (16,32,48,96):
        block = [r for r in data if int(r['streams'])==n and int(r['tile'])==tile]
        ratios = [int(r['separate_ns'])/int(r['shared_ns']) for r in block]
        print(n,tile,round(median(ratios),3),sum(x>1 for x in ratios))
