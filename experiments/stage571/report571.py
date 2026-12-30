"""Show median paired full/selective ratios and lookup share by benchmark."""
from pathlib import Path
from statistics import median
import csv

ROOT = Path(__file__).resolve().parent.parent
for n in (568,569,570,573):
    with (ROOT/f'stage{n}'/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for key in dict.fromkeys((r['policy'],r['domain'],r['batch']) for r in rows):
        g = [r for r in rows if (r['policy'],r['domain'],r['batch'])==key]
        assert len(g)==2
        print(n,*key,*(round(median(int(r[k])/1e6 for r in g),1) for k in ('full','sparse')),
              *(round(median(int(r[a])/int(r[b]) for r in g),3)
                for a,b in (('full','sparse'),('lookup0','full'))))
