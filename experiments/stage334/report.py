"""Median timing, latency and peak selector rate."""
from pathlib import Path
from statistics import median
import csv
import sys
for n in sys.argv[1:]:
    with (Path(__file__).resolve().parent.parent/f'stage{n}/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for m in dict.fromkeys(r['mode'] for r in rows):
        runs = [r for r in rows if r['mode']==m]
        fmax = median(float(r['MHz']) for r in runs)
        latency = int(runs[0]['cycles'])
        ii = 4 if n=='337' else latency
        print(n,m,runs[0]['cells'],latency,round(fmax,2),round(1000*latency/fmax,2),round(fmax/ii,2))
