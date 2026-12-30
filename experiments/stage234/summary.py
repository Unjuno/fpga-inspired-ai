import csv
from pathlib import Path
from collections import defaultdict,Counter
for stage in (234,235):
    stats = defaultdict(Counter)
    with (Path(__file__).resolve().parents[1]/f'stage{stage}/raw.csv').open() as f:
        for row in csv.DictReader(f):
            stats[row['mode']].update({k:int(row[k]) for k in ('tokens','accepted','hits','lost','correct')})
    for mode,r in stats.items():
        print(stage,mode,r['accepted'],r['hits'],r['lost'],r['hits']-r['lost'],f"{r['correct']/r['tokens']:.3%}")
