"""Report newer skip percentages and separate place-and-route medians."""
from pathlib import Path
from collections import defaultdict
from statistics import median
import csv
import sys
for n in sys.argv[1:] or ['293','294']:
    counts = defaultdict(int)
    totals = defaultdict(int)
    routes = defaultdict(list)
    with (Path(__file__).resolve().parents[1]/f'stage{n}/raw.csv').open() as f:
        for r in csv.DictReader(f):
            if 'MHz' in r:
                routes[r['mode']].append(r)
            elif int(r['input'].split('_')[0])>=124:
                counts[r['policy'],r['mode']] += int(r['skips'])
                totals[r['policy'],r['mode']] += 32
    for p in dict.fromkeys(k[0] for k in counts):
        print(n,p,*[round(100*counts[p,m]/totals[p,m],2) for m in ('reference','greedy','full3')])
    for p,rows in routes.items():
        print(n,p,rows[0]['cells'],round(median(float(r['MHz']) for r in rows),2))
