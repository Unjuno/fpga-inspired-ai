"""Aggregate all per-arm results; verify preregistered criteria."""
from pathlib import Path
import csv,statistics
R=Path(__file__).resolve().parent

def write(name,rows):
 with (R/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 return rows
for prefix in ('raw','curve','events','checks'):
 rows=[]
 for p in sorted(R.glob(prefix+'_*.csv')):
  with p.open() as f:rows.extend(csv.DictReader(f))
 write(prefix+'.csv',rows)
rows=list(csv.DictReader((R/'raw.csv').open())); keyed={(int(r['D']),int(r['seed']),r['mode']):r for r in rows}; pairs=sorted({(int(r['D']),int(r['seed'])) for r in rows});assert len(rows)==len(keyed)==30
summary=[]
for D in (168,288):
 for mode in ('dense','narrow','mapped','oneshot','progressive','adaptive'):
  rr=[r for r in rows if int(r['D'])==D and r['mode']==mode];med=lambda k:statistics.median(float(r[k]) for r in rr)
  delta=[float(r['test_nll'])-float(keyed[D,int(r['seed']),'dense']['test_nll']) for r in rr];speed=[100*(1-float(r['total_sec'])/float(keyed[D,int(r['seed']),'dense']['total_sec'])) for r in rr];mac=[100*(1-(int(r['train_forward_mac'])+int(r['reconfig_forward_mac']))/int(keyed[D,int(r['seed']),'dense']['train_forward_mac'])) for r in rr]
  summary.append(dict(D=D,mode=mode,n=len(rr),params=int(rr[0]['final_params']),nll=med('test_nll'),ppl=med('test_ppl'),sec=med('total_sec'),reconfig=med('reconfig_sec'),train_sec=med('train_sec'),speed_pct=statistics.median(speed),speed_min=min(speed),speed_max=max(speed),delta_nll=statistics.median(delta),mac_reduction_pct=statistics.median(mac)))
write('summary.csv',summary)
criteria=[]
for D,seed in pairs:
 dd,na,ma,on=[keyed[D,seed,m] for m in ('dense','narrow','mapped','oneshot')]
 for m in ('progressive','adaptive'):
  r=keyed[D,seed,m];nl=float(r['test_nll']);t=float(r['total_sec']);a=nl<=float(ma['test_nll'])-.02;b=nl<=float(dd['test_nll'])+.05;c=t<=float(dd['total_sec'])*.9;d=nl<=float(na['test_nll']);e=nl<float(on['test_nll']) and t<=float(on['total_sec'])
  criteria.append(dict(D=D,seed=seed,mode=m,vs_mapped=a,vs_dense_nll=b,vs_dense_time=c,vs_narrow=d,all_pass=a and b and c and d,better_than_oneshot=e,delta_mapped=nl-float(ma['test_nll']),delta_narrow=nl-float(na['test_nll']),delta_dense=nl-float(dd['test_nll']),time_saving_pct=100*(1-t/float(dd['total_sec']))))
write('criteria.csv',criteria)
for mode in ('progressive','adaptive'):
 rr=[r for r in criteria if r['mode']==mode];print(mode,'joint criterion:',sum(r['all_pass'] for r in rr),'/',len(rr))
