from collections import Counter,defaultdict
from pathlib import Path
import csv

totals = defaultdict(Counter)
with (Path(__file__).resolve().parent/'raw.csv').open() as f:
    for row in csv.DictReader(f):
        s = totals[row['depth'],row['input']]
        s.update({k:int(row[k]) for k in ('token_diff','path_diff','correct','ctx_correct')})
        s['different'] += int(row['first_diff'])<32
        s['immediate'] += int(row['first_diff'])==0
for k,s in totals.items():
    print(*k,s['different'],s['immediate'],s['token_diff'],s['path_diff'],s['correct'],s['ctx_correct'])
