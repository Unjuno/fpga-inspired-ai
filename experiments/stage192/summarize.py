from pathlib import Path
from collections import defaultdict
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage185'))
from collect import collect


def summarize(root,keys,n):
    collect(root,[116,117,118],','.join(['seed',*keys,'dataset,input,tokens,correct,targets,predictions,hits,nll']),n)
    groups = defaultdict(list)
    with (root/'raw.csv').open() as f:
        for r in csv.DictReader(f):
            groups[tuple(r[k] for k in keys+['dataset'])].append(r)
    for key,rows in groups.items():
        total,correct,t,p,h,nll = [sum(float(r[k]) for r in rows)
            for k in 'tokens correct targets predictions hits nll'.split()]
        print(*key,f'{correct/total:.2%} {nll/total:.3f} {h:.0f}/{t:.0f} {p-h:.0f} {h/t:.2%}')


if __name__=='__main__':
    summarize(ROOT,['factor'],440)
