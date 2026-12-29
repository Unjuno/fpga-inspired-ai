from policy import *
from statistics import median
from collections import defaultdict
def score():
 groups=defaultdict(list)
 for k,z in json.load(open('freeze.json')).items():
  for seed in range(34102,34105):
   x={m:p.read(k,seed,m) for m in p.MODES}
   for pct,c,t,probe,m in z['plans']:
    ok=[p.secs(r) for r in x.values() if p.peak(r)<=c and abs(r['nll']-x['full']['nll'])<=.005]
    fail=m!=None and p.peak(x[m])>c
    bad=m!=None and abs(x[m]['nll']-x['full']['nll'])>.005
    regret=100*(p.secs(x[m])/min(ok)-1) if m and not fail and not bad else None
    groups[t].append(dict(k=k,seed=seed,pct=pct,pick=m,feasible=bool(ok),miss=bool(ok) and not m,unsafe=fail,bad=bad,regret=regret,extra=probe))
 for t,g in groups.items():
  reg=[r['regret'] for r in g if r['regret']!=None]
  print(t,len(g),len(reg),*[sum(r[f] for r in g) for f in ('feasible','miss','unsafe','bad')],round(median(reg),2),sum(bool(r['extra']) for r in g))
 json.dump(groups,open('primary.json','w'))
if __name__=='__main__':score()
