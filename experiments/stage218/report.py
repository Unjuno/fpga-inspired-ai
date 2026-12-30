from pathlib import Path
from collections import Counter,defaultdict
import csv
ROOT = Path(__file__).resolve().parent
parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
assert all(len(p.splitlines())==16 for p in parts)
path = ROOT/'raw.csv'
path.write_text('seed,dataset,mode,rule,tokens,baseline,correct,bank_hits,lost,gained\n'+''.join(parts))
stats = defaultdict(Counter)
with path.open() as f:
    for r in csv.DictReader(f):
        stats[r['mode'],r['rule'],r['dataset']].update({k:int(r[k]) for k in ('tokens','baseline','correct','bank_hits','lost','gained')})
for key,r in stats.items():
    print(*key,f"{r['correct']/r['tokens']:.3%}",r['correct']-r['baseline'],r['bank_hits'],r['lost'],r['gained'])
