"""Verify completed seeds, preserve paired inference units, and write derived summaries."""
import csv,json,math,pathlib,statistics as st,random
R=pathlib.Path(__file__).resolve().parent
seeds=list(range(2401,2406)); modes=('rotate','biased','raw','relative')
r=json.loads((R/'results.json').read_text());d={(x['seed'],x['mode']):x for x in r}
assert len(r)==len(d)==20 and set(d)=={(i,m) for i in seeds for m in modes}
checks=[]
for seed in seeds:
 order=list(modes);random.Random(seed+41).shuffle(order)
 assert [x['mode'] for x in r if x['seed']==seed]==order
 for mode in modes:
  x=d[seed,mode];a=x['trace'];assert len(a)==180 and all(j in range(3) for j in a)
  assert x['counts']==[a.count(j) for j in range(3)] and sum(x['counts'])==180
  assert math.isfinite(x['nll']) and math.isfinite(x['seconds']) and x['seconds']>0
  if mode=='rotate':assert a==[(i+seed)%3 for i in range(180)]
  if mode=='biased':assert a==[(0,1,0,2,0)[i%5] for i in range(180)]
  age=[0]*3;max_age=0
  for j in a:
   age=[0 if k==j else age[k]+1 for k in range(3)];max_age=max(max_age,*age)
  checks.append(dict(seed=seed,mode=mode,layer_updates=x['counts'],max_consecutive_inactive_steps=max_age))
summary=[];paired=[]
for mode in modes:
 a=[d[i,mode] for i in seeds]
 summary.append(dict(mode=mode,n=len(a),median_nll=st.median(x['nll'] for x in a),median_seconds=st.median(x['seconds'] for x in a),min_seconds=min(x['seconds'] for x in a),max_seconds=max(x['seconds'] for x in a),mean_layer0_updates=st.mean(x['counts'][0] for x in a),mean_layer1_updates=st.mean(x['counts'][1] for x in a),mean_layer2_updates=st.mean(x['counts'][2] for x in a)))
for ref in ('raw','biased','rotate'):
 for i in seeds:
  a,b=d[i,'relative'],d[i,ref];paired.append(dict(seed=i,reference=ref,delta_nll=a['nll']-b['nll'],time_overhead_pct=100*(a['seconds']/b['seconds']-1),different_selection_steps=sum(j!=k for j,k in zip(a['trace'],b['trace']))))
comparisons={}
for ref in ('raw','biased','rotate'):
 a=[p for p in paired if p['reference']==ref];v=[p['delta_nll'] for p in a];t=[p['time_overhead_pct'] for p in a]
 comparisons[ref]=dict(median_delta_nll=st.median(v),min_delta_nll=min(v),max_delta_nll=max(v),better_nll=sum(x<0 for x in v),median_time_overhead_pct=st.median(t),min_time_overhead_pct=min(t),max_time_overhead_pct=max(t))
criteria={ref:comparisons[ref]['median_delta_nll']<=-.005 and comparisons[ref]['better_nll']>=4 for ref in ('raw','biased')}
criteria['time']=comparisons['raw']['median_time_overhead_pct']<=5
for name,rows in [('summary.csv',summary),('paired.csv',paired)]:
 with (R/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
interrupted=json.loads((R/'interrupted_results.json').read_text());repeated=[dict(seed=x['seed'],mode=x['mode'],nll_difference=d[x['seed'],x['mode']]['nll']-x['nll'],trace_identical=d[x['seed'],x['mode']]['trace']==x['trace']) for x in interrupted if x['seed']==2402]
assert len(repeated)==2 and all(x['nll_difference']==0 and x['trace_identical'] for x in repeated)
report=dict(records=len(r),adaptation_steps=sum(len(x['trace']) for x in r),complete_pretraining_steps=5*280,total_complete_steps=5*280+20*180,comparisons=comparisons,criteria=criteria,primary_pass=all(criteria.values()),checks=checks,repeated_interrupted_records=repeated)
(R/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))
