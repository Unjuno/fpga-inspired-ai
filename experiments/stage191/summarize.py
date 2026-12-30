from pathlib import Path
import csv
import sys
from collections import defaultdict
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage185'))
from collect import collect

collect(ROOT,[116,117,118],'seed,policy,classes,low,high,dataset,input,tokens,correct,top64,private,shared_seen,unseen,nll',264)
groups = defaultdict(list)
with (ROOT/'raw.csv').open() as f:
    for r in csv.DictReader(f):
        groups[r['policy'],r['dataset']].append(r)
for key,rows in groups.items():
    n,hits,mid,low,unseen,nll = [sum(float(r[k]) for r in rows)
        for k in 'tokens correct private shared_seen unseen nll'.split()]
    print(*key,rows[0]['low'],rows[0]['high'],f'{hits/n:.2%} {nll/n:.3f}',mid,low,unseen)
