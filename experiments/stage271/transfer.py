"""Separate earlier calibration from newer fixed-placement transfer."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
totals = defaultdict(Counter)
for stage in (269,270,271,273):
    with (Path(__file__).resolve().parents[1]/f'stage{stage}/raw.csv').open() as f:
        for r in csv.DictReader(f):
            if r['k']=='32':
                totals[stage,r['layout'],r['dataset']].update({k:int(r[k]) for k in ('skips','tokens','words')})
for (stage,m,d),r in totals.items():
    if d=='earlier':
        new = totals[stage,m,'newer']
        print(stage,m,*[round(100*s['skips']/s['tokens'],2) for s in (r,new)],
              round(100*(1-new['words']/new['tokens']/2944),2))
