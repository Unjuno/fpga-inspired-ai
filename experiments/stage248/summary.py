"""Pool scan counts and projected cycle savings."""
from collections import Counter,defaultdict
import csv
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
for stage in (246,247):
    routes = defaultdict(list)
    with (root.parent/f'stage{stage}/raw.csv').open() as f:
        for row in csv.DictReader(f):
            routes[row['mode']].append(row)
    for mode,rows in routes.items():
        print(stage,mode,rows[0]['cells'],rows[0]['ram'],
              round(median(float(r['MHz']) for r in rows),2),rows[0]['hits'])

totals = defaultdict(Counter)
with (root/'raw.csv').open() as f:
    for r in csv.DictReader(f):
        totals[r['mode']].update({k:int(r[k]) for k in
                                  ('full','pairs','single','mask_cycles','scrub_cycles')})
for mode,r in totals.items():
    print(mode,r['full'],r['pairs'],r['single'],r['mask_cycles'],r['scrub_cycles'],
          f"{1-r['scrub_cycles']/(643*3*32*3336):.2%}")
