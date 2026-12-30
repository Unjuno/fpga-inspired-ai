from collections import Counter,defaultdict
import csv
from pathlib import Path
for n in (264,265):
    stats = defaultdict(Counter)
    with (Path(__file__).resolve().parents[1]/f'stage{n}/raw.csv').open() as f:
        for r in csv.DictReader(f):
            stats[r['k'],r['bound'],r['shift']].update({k:int(r[k]) for k in ('skips','changed','tokens')})
    for k,s in stats.items():
        print(n,*k,s['skips'],s['changed'],round(100*s['skips']/s['tokens'],2))
