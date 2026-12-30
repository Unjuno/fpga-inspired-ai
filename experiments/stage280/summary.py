"""Count aggregate checkpoint usage on newer inputs."""
from collections import Counter,defaultdict
from pathlib import Path
import csv

stats = defaultdict(Counter)
with (Path(__file__).resolve().parent/'raw.csv').open() as f:
    for r in csv.DictReader(f):
        stats[r['ways'],r['bits']].update({k:int(r[k]) for k in ('candidates','checks','tokens','cost')})
for key,r in stats.items():
    t = r['tokens']
    print(*key,round(r['candidates']/t,2),round(r['checks']/t,2),round(100*(1-r['cost']/t/2944),3))
