import csv
from pathlib import Path
from collections import Counter,defaultdict
stats = defaultdict(Counter)
with Path(__file__).with_name('raw.csv').open() as f:
    for r in csv.DictReader(f):
        stats[r['context'],r['entries'],r['confirm']].update({k:int(r[k]) for k in ('matches','taken','hits','lost','bank_hits')})
for key,r in stats.items():
    print(*key,r['matches'],r['taken'],r['hits'],r['lost'],r['hits']-r['lost'],r['bank_hits'])
