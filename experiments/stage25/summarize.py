import pathlib,json,statistics as st,csv,hashlib
R=pathlib.Path(__file__).resolve().parent
runs=[json.loads((R/f'seed_{s}.json').read_text()) for s in range(2501,2506)]
MODES=('loop','foreach','fused','stream_single','stream_batch');rows=[];paired=[]
assert [r['seed'] for r in runs]==list(range(2501,2506))
assert all(r['manifest']==runs[0]['manifest'] and r['environment']==runs[0]['environment'] for r in runs)
assert all(set(a['ns'])==set(MODES) and all(len(v)==20 and min(v)>0 for v in a['ns'].values()) for r in runs for a in r['micro'])
assert sum(len(v) for r in runs for a in r['micro'] for v in a['ns'].values())==1000
assert all(len(r['training'])==5 and set(x['mode'] for x in r['training'])==set(MODES) and all(len(x['step_ns'])==80 and len(x['curve'])==8 and x['ns']>sum(x['step_ns'])>0 for x in r['training']) for r in runs)
assert all(r['audit']['missing_grad_unchanged'] and all(e[0]<2e-5 and max(e[1:])<1e-4 for e in r['audit']['errors'].values()) for r in runs)
assert max(y for r in runs for a in r['micro'] for y in a['max_weight_abs'].values())<2e-5
for i,scope in enumerate(('model','4M','training_optimizer','training_total')):
 for k in MODES:
  t=[];b=[];quality=[]
  for r in runs:
   if i<2:
    a=r['micro'][i];u=st.median(a['ns'][k]);v=st.median(a['ns']['fused']);q=None
   else:
    a={x['mode']:x for x in r['training']};z=a[k];f=a['fused'];u=st.median(z['step_ns']) if i==2 else z['ns'];v=st.median(f['step_ns']) if i==2 else f['ns'];q=z['nll']-f['nll'];quality.append(abs(q))
   t.append(u/1e6);b.append(v/1e6);paired.append(dict(scope=scope,seed=r['seed'],mode=k,ms=u/1e6,fused_ms=v/1e6,reduction_pct=100*(1-u/v),nll_diff=q))
  red=[100*(1-u/v) for u,v in zip(t,b)]
  rows.append(dict(scope=scope,mode=k,n=len(t),median_ms=st.median(t),min_ms=min(t),max_ms=max(t),median_reduction_pct=st.median(red),min_pct=min(red),max_pct=max(red),faster=sum(v>0 for v in red),max_abs_nll_diff=max(quality) if quality else ''))
for name,rs in [('summary.csv',rows),('paired.csv',paired)]:
 with (R/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
audit={k:[max(r['audit']['errors'][k][i] for r in runs) for i in range(4)] for k in MODES};mxd=max(y for r in runs for a in r['micro'] for y in a['max_weight_abs'].values())
# Counterfactual: keep all non-optimizer times at fused baseline, replace only measured optimizer sum.
cf=[];frac=[];sumred=[]
for r in runs:
 a={x['mode']:x for x in r['training']};f=a['fused'];s=a['stream_batch'];fo=sum(f['step_ns']);so=sum(s['step_ns']);frac.append(fo/f['ns']);cf.append(100*(fo-so)/f['ns']);sumred.append(100*(1-so/fo))
primary={r['scope']:r for r in rows if r['mode']=='stream_batch'};passed={k:(primary[k]['median_reduction_pct']>=5 and primary[k]['faster']==5) for k in ('model','4M','training_total')};passed['quality']=primary['training_total']['max_abs_nll_diff']<=.005
report=dict(audit_max_by_mode=audit,micro_max_weight_diff=mxd,missing_gradient_unchanged=True,optimizer_fraction_fused_median=st.median(frac),optimizer_sum_paired_reduction_median=st.median(sumred),counterfactual_total_reduction_pct_median=st.median(cf),counterfactual_range=[min(cf),max(cf)],criteria=passed,overall=all(passed.values()),micro_timings=1000,training_runs=25,training_steps=2000)
(R/'audit_summary.json').write_text(json.dumps(report,indent=2)+'\n');print((R/'summary.csv').read_text());print(json.dumps(report,indent=2))
