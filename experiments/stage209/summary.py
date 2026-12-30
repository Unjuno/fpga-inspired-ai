from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
from results import collect

rows = collect(ROOT,'method,dataset,lower,tokens,cycles,baseline,correct,flips,hits',106)
for method in ('svd','direct'):
    for dataset in ('stage124','stage112'):
        group = [r for r in rows if r['method']==method and r['dataset']==dataset]
        n,c,base,correct,flips,hits = [sum(int(r[k]) for r in group)
            for k in ('tokens','cycles','baseline','correct','flips','hits')]
        p95 = next(int(r['lower']) for r in group
                   if sum(int(t['tokens']) for t in group if int(t['lower'])<=int(r['lower']))>=.95*n)
        print(method,dataset,n,round(c/n,2),p95,base,correct,flips,hits)
