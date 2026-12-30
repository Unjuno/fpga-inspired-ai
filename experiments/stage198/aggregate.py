from pathlib import Path
import sys
import csv
from collections import Counter,defaultdict
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage185'))
from collect import collect

collect(ROOT,[116,117,118],'seed,method,dataset,order,step,multiplier,tokens,macs,live,flips,hits,correct',32)
groups = defaultdict(Counter)
with (ROOT/'raw.csv').open() as f:
    for r in csv.DictReader(f):
        groups[r['method'],r['order'],r['step']].update({k:int(r[k]) for k in ('tokens','macs','live','flips','hits','correct')})
for key,r in groups.items():
    print(*key,f"{r['macs']/(434*12*r['tokens']):.2%}",r['flips'],r['hits'],r['correct'])
