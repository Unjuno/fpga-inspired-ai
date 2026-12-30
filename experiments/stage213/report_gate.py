import csv
from pathlib import Path
from collections import Counter,defaultdict
ROOT = Path(__file__).resolve().parent
parts = [(ROOT/f'rows_{seed}.csv').read_text() for seed in (116,117,118)]
assert all(len(part.splitlines())==24 for part in parts)
path = ROOT/'raw.csv'
path.write_text('seed,dataset,method,percent,allowed,tokens,baseline,calls,taken,hits,lost,correct\n'+''.join(parts))
stats = defaultdict(Counter)
with path.open() as f:
    for r in csv.DictReader(f):
        stats[r['method'],r['percent']].update({k:int(r[k]) for k in ('tokens','calls','taken','hits','lost')})
for key,r in stats.items():
    print(*key,f"{r['calls']/r['tokens']:.2%}",r['taken'],r['hits'],r['lost'],r['hits']-r['lost'])
