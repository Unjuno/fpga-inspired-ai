import csv
from pathlib import Path
from collections import Counter,defaultdict
ROOT = Path(__file__).resolve().parent
parts = [(ROOT/f'rows_{seed}.csv').read_text() for seed in (116,117,118)]
assert all(len(p.splitlines())==12 for p in parts)
path = ROOT/'raw.csv'
path.write_text('seed,dataset,bits,mode,tokens,baseline,taken,hits,lost,correct\n'+''.join(parts))
stats = defaultdict(Counter)
with path.open() as f:
    for r in csv.DictReader(f):
        stats[r['bits'],r['mode']].update({k:int(r[k]) for k in ('taken','hits','lost')})
for key,r in stats.items():
    print(*key,r['taken'],r['hits'],r['lost'],r['hits']-r['lost'])
