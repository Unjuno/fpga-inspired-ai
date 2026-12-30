from pathlib import Path
import csv
import sys
from collections import defaultdict
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage185'))
from collect import collect

collect(ROOT,[116,117,118],'seed,budget,factor,classes,dataset,input,tokens,correct,rare,rare_predictions,rare_hits,nll,flips',440)
groups = defaultdict(list)
with (ROOT/'raw.csv').open() as f:
    for r in csv.DictReader(f):
        groups[r['budget'],r['factor'],r['dataset']].append(r)
for key,rows in groups.items():
    tokens,correct,rare,pred,hits,nll = [sum(float(r[k]) for r in rows)
        for k in 'tokens correct rare rare_predictions rare_hits nll'.split()]
    print(*key,sum(int(r['flips']) for r in rows),f'{correct/tokens:.2%} {nll/tokens:.3f} {rare/tokens:.2%} {pred/tokens:.2%} {hits/rare:.2%}')
