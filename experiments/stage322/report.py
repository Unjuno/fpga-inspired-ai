"""Paired transfer counts and mean skips at each budget."""
import csv
from pathlib import Path
from statistics import mean
with Path(__file__).with_name('raw.csv').open() as f:
    rows = list(csv.DictReader(f))
for budget in ('0','16','32','64','96'):
    scores = {}
    for m in ('hill','shuffle','adjacent','similar','distant'):
        block = [r for r in rows if r['budget']==budget and r['method']==m]
        scores[m] = {r['seed']:int(r['total']) for r in block}
        delta = [v-scores['hill'][s] for s,v in scores[m].items()]
        print(budget,m,round(mean(int(r['calibration']) for r in block),2),
              round(mean(scores[m].values()),2),sum(x>0 for x in delta),delta.count(0),sum(x<0 for x in delta))
