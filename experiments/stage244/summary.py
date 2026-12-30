"""Separate the two source groups before pooling over repeated head seeds."""
from collections import Counter,defaultdict
from pathlib import Path
import csv

for stage in (244,245):
    stats = defaultdict(Counter)
    with (Path(__file__).resolve().parents[1]/f'stage{stage}/raw.csv').open() as f:
        for r in csv.DictReader(f):
            group = 124 if int(r['input'].split('_')[0])<124 else 242
            stats[group,r['mode']].update({k:int(r[k]) for k in
                    ('correct','prefix','tokens','repeat4','uses','changes')})
    for (group,mode),s in stats.items():
        print(stage,group,mode,s['correct'],s['prefix'],s['uses'],s['changes'],
              round(s['repeat4']*32/s['tokens'],2))
