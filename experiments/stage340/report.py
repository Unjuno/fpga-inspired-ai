from pathlib import Path
import csv
from collections import defaultdict
rows = defaultdict(dict)
with Path(__file__).with_name('raw.csv').open() as f:
    for r in csv.DictReader(f):
        rows[r['mode']][r['seed'],r['input'],r['window'],r['step'],r['path']] = r
for mode,d in rows.items():
    for p in ('full','kv'):
        pairs = [(r,d[s,i,w,t,'full']) for (s,i,w,t,path),r in d.items() if p==path]
        print(mode,p,len(pairs),sum(a['winner']!=b['winner'] for a,b in pairs),
              sum(a['winner']==a['target'] for a,b in pairs),sum(int(a['skip']) for a,b in pairs),
              sum(int(a['cost']) for a,b in pairs))
