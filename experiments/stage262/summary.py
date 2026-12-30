"""Pool repeated head seeds, with one counter per event policy."""
from pathlib import Path
from collections import Counter,defaultdict
import csv
import sys

for stage in sys.argv[1:] or ['262']:
    stats = defaultdict(Counter)
    with (Path(__file__).resolve().parents[1]/f'stage{stage}/raw.csv').open() as f:
        for r in csv.DictReader(f):
            stats[r['mode']].update({k:int(v) for k,v in r.items() if k not in ('dataset','seed','mode')})
    print(stage,'mode correct delta flips block_skip% scan_skip%')
    for mode,r in stats.items():
        print(mode,r['correct'],r['correct']-stats['dense']['correct'],r['flips'],
              round(100*(1-r['writes']/r['tokens']/24),2),
              round(100*(1-r.get('scans',r['tokens'])/r['tokens']),2))
