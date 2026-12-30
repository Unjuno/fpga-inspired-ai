"""Summarize exact temporal certificates including all fallback scans."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import sys

for stage in sys.argv[1:] or ('269',):
    stats = defaultdict(Counter)
    with (Path(__file__).resolve().parents[1]/f'stage{stage}/raw.csv').open() as f:
        for r in csv.DictReader(f):
            stats[r['k'],r['layout']].update({k:int(r[k]) for k in ('tokens','skips','absent','words')})
    print(stage,'K layout skipped absent skipped% saved%')
    for key,r in stats.items():
        print(*key,r['skips'],r['absent'],round(100*r['skips']/r['tokens'],2),
              round(100*(1-r['words']/r['tokens']/2944),2))
