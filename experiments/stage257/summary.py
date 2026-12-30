"""Report per-snapshot position matches alongside pooled policy metrics."""
from collections import Counter,defaultdict
import csv
from pathlib import Path
for stage in (257,259):
    totals = defaultdict(Counter)
    with (Path(__file__).resolve().parents[1]/f'stage{stage}/raw.csv').open() as f:
        for r in csv.DictReader(f):
            s = totals[r['mode']]
            s['earlier' if int(r['input'].split('_')[0])<124 else 'newer'] += int(r['correct'])
            s.update({k:int(r[k]) for k in ('prefix','uses','repeat4')})
    for mode,r in totals.items():
        print(stage,mode,r['earlier'],r['newer'],r['prefix'],r['uses'],round(r['repeat4']/1929,2))
