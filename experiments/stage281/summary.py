"""Pool scan paths and keep the two snapshots separate."""
from collections import defaultdict,Counter
from pathlib import Path
import sys
import csv
for stage in sys.argv[1:] or ['281']:
    totals = defaultdict(Counter)
    with (Path(__file__).resolve().parents[1]/f'stage{stage}/raw.csv').open() as f:
        for r in csv.DictReader(f):
            group = 'earlier' if int(r['input'].split('_')[0])<124 else 'newer'
            for name in (group,'both'):
                t = totals[name,r['mode']]
                t['windows'] += 1
                t.update({k:int(v) for k,v in r.items() if k not in ('seed','mode','input','window')})
    for key,t in totals.items():
        n = t['windows']
        print(*key,t['correct'],*[t[k] for k in ('r3','r11','r19','r32','failed')],
              round(100*(31*n-t['failed'])/(32*n),2),round(100*(1-t['cost']/(32*n*2944)),2),
              t['vetoed'],round(t['distinct']/n,2),round(t['repeat4']/n,2))
