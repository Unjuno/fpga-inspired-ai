"""Recompute Stage33R summaries and audit all final state hashes."""
import pathlib,json,csv,statistics as st,math,hashlib,sys,os
import selector as s
R=pathlib.Path(__file__).resolve().parent
MiB=2**20

def writecsv(name,rs):
 with (R/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
def dump(name,obj):(R/name).write_text(json.dumps(obj,separators=(',',':'))+'\n')
def med(a):return st.median(a) if a else None
rows={(k,seed,m):s.read(k,seed,m) for k in s.WORK for seed in (s.DEV,*s.TEST) for m in s.MODES}
assert len(rows)==63 and all((R/f'exit_{k}_{seed}_{m}').read_text().strip()=='0' for k,seed,m in rows)
assert all(len(r['ns'])==len(r['curve'])==r['steps']==s.STEPS and min(r['ns'])>0 and math.isfinite(r['nll']) and r['grad_rel']<1e-5 and r['loss_abs']<1e-5 for r in rows.values())
assert len({(r['workload'],r['seed'],r['mode']) for r in rows.values()})==63
f=json.loads((R/'frozen.json').read_text());e=json.loads((R/'exhaustive.json').read_text());assert f['coefficients']==s.coefficients()
# Verify the immutable decisions without replacing their timestamps.
for p,q in zip(f['plans'],e['plans']):
 k=p['workload'];d,B,t=s.WORK[k];anchors={m:dict(peak=s.peak(rows[k,s.DEV,m]),time=s.secs(rows[k,s.DEV,m])) for m in ('m1','full')};pr=s.forecasts(d,B,t,s.STEPS,anchors,s.MODES,f['coefficients'])
 assert p['forecasts']==pr and p['anchors']==anchors and p['cap']==int(anchors['full']['peak']*p['fraction'])
 for col,kind in [('selected','peak'),('naive','naive'),('no_route','no_route')]:assert p[col]==s.choose(pr,p['cap'],kind)
 a={m:rows[k,s.DEV,m] for m in s.MODES};eligible=[m for m,r in a.items() if s.peak(r)+s.GUARD<=p['cap'] and abs(r['nll']-a['full']['nll'])<=.005]
 assert q['feasible']==eligible and q['selected']==(min(eligible,key=lambda m:(s.secs(a[m]),m)) if eligible else None)
# Storage check: each microbatch and its possibly nonuniform last chunk.
storage=[];candidates=[]
for (k,seed,m),r in rows.items():
 d,B,t=s.WORK[k];mb,route=s.cfg(B,m);assert r['parameters']==27*d*d+2055*d
 assert r['input_backing_bytes']==s.STEPS*B*(t+1)*8 and len(r['saved_bytes'])==math.ceil(B/mb)
 assert r['tokens']==s.STEPS*B*t and r['microbatch']==mb and r['route']==route
 pred=[]
 for i,actual in enumerate(r['saved_bytes']):
  n=min(mb,B-i*mb);v=s.saved(d,B,t,s.STEPS,n,route);pred.append(v);storage.append(dict(workload=k,seed=seed,mode=m,route=route,chunk=i,mb=n,predicted=v,actual=actual,error=v-actual,rel=abs(v-actual)/actual))
 ref=rows[k,seed,'full'];candidates.append(dict(workload=k,seed=seed,mode=m,route=route,params=r['parameters'],microbatch=mb,peak_mib=s.peak(r)/MiB,increment_mib=(s.peak(r)-r['before']['VmRSS'])/MiB,saved_mib=max(r['saved_bytes'])/MiB,predicted_saved_mib=max(pred)/MiB,seconds=s.secs(r),rss_reduction_pct=100*(1-s.peak(r)/s.peak(ref)),time_reduction_pct=100*(1-s.secs(r)/s.secs(ref)),nll=r['nll'],nll_delta=r['nll']-ref['nll'],grad_rel=r['grad_rel'],loss_abs=r['loss_abs']))
writecsv('candidates.csv',candidates);writecsv('storage_audit.csv',storage)
hist=s.hist();hstore=[];predrows=[]
for r in hist:
 d,B=map(int,r['workload'][1:].split('b'));t=128;mb=r['microbatch'];route=r['route']
 for i,a in enumerate(r['saved_bytes']):
  v=s.saved(d,B,t,6,min(mb,B-i*mb),route);hstore.append(dict(workload=r['workload'],seed=r['seed'],mode=r['mode'],chunk=i,actual=a,predicted=v,error=v-a,rel=abs(v-a)/a))
writecsv('historical_storage.csv',hstore)
def addpred(dataset,k,seed,m,r,pred):
 # Anchors are only direct measurements on dev seed; all held-out rows are predictions.
 for method in ('peak','naive','no_route'):
  p=pred[method];a=s.peak(r);inc=a-r['before']['VmRSS'];err=p-a
  predrows.append(dict(dataset=dataset,workload=k,seed=seed,mode=m,route=r['route'],method=method,actual_mib=a/MiB,pred_mib=p/MiB,error_mib=err/MiB,abs_rel=abs(err)/a,increment_rel=abs(err)/max(1,inc),guard_covered=p+s.GUARD>=a,underpred=p<a,actual_seconds=s.secs(r),pred_seconds=pred['time']))
for k in s.WORK:
 p=next(x for x in f['plans'] if x['workload']==k)['forecasts']
 for seed in s.TEST:
  for m in s.MODES:addpred('new',k,seed,m,rows[k,seed,m],p[m])
# Retrospective: historical medians of dev anchors and the historical development-only route coefficients.
for k in sorted({r['workload'] for r in hist}):
 d,B=map(int,k[1:].split('b'));a={(r['seed'],r['mode']):r for r in hist if r['workload']==k};modes=sorted({m for seed,m in a})
 anchors={name:dict(peak=med([s.peak(a[seed,m]) for seed in (3201,3202)]),time=med([s.secs(a[seed,m]) for seed in (3201,3202)])) for name,m in [('m1','m1'),('full',f'm{B}')]} 
 p=s.forecasts(d,B,128,6,anchors,modes,f['coefficients'])
 for seed in (3203,3204,3205):
  for m in modes:addpred('historical',k,seed,m,a[seed,m],p[m])
writecsv('predictions.csv',predrows)
ps=[]
for dataset in ('historical','new'):
 for method in ('peak','naive','no_route'):
  for route in ('all','eager','selective','checkpoint'):
   a=[r for r in predrows if r['dataset']==dataset and r['method']==method and (route=='all' or r['route']==route)]
   ps.append(dict(dataset=dataset,method=method,route=route,n=len(a),median_abs_error_mib=med([abs(r['error_mib']) for r in a]),median_abs_pct=100*med([r['abs_rel'] for r in a]),median_increment_error_pct=100*med([r['increment_rel'] for r in a]),median_bias_mib=med([r['error_mib'] for r in a]),worst_underprediction_mib=max([max(0,-r['error_mib']) for r in a]),guard_covered=sum(r['guard_covered'] for r in a),underpredicted=sum(r['underpred'] for r in a)))
writecsv('prediction_summary.csv',ps)
non=[]
for dataset in ('historical','new'):
 for method in ('peak','naive','no_route'):
  a=[r for r in predrows if r['dataset']==dataset and r['method']==method and r['mode'] not in ('m1','full',('m'+r['workload'].split('b')[-1]) if dataset=='historical' else 'full')]
  non.append(dict(dataset=dataset,method=method,n=len(a),median_abs_error_mib=med([abs(r['error_mib']) for r in a]),worst_underprediction_mib=max(max(0,-r['error_mib']) for r in a),guard_covered=sum(r['guard_covered'] for r in a)))
writecsv('prediction_nonanchor.csv',non)

pol=[]
for p,q in zip(f['plans'],e['plans']):
 k=p['workload'];cap=p['cap']
 for policy,m in [('two_anchor',p['selected']),('naive',p['naive']),('no_route',p['no_route']),('fixed_m4','m4'),('exhaustive',q['selected'])]:
  for seed in s.TEST:
   ref=rows[k,seed,'full'];eligible=[j for j in s.MODES if s.peak(rows[k,seed,j])<=cap and abs(rows[k,seed,j]['nll']-ref['nll'])<=.005];oracle=min(eligible,key=lambda j:(s.secs(rows[k,seed,j]),j)) if eligible else None
   a=rows[k,seed,m] if m else None
   feasible=bool(a and s.peak(a)<=cap and abs(a['nll']-ref['nll'])<=.005)
   pol.append(dict(workload=k,fraction=p['fraction'],seed=seed,policy=policy,mode=m or 'abstain',cap_mib=cap/MiB,peak_mib=s.peak(a)/MiB if a else '',feasible=int(feasible),oracle=oracle or 'none',n_feasible=len(eligible),avoidable_abstention=int(a is None and bool(eligible)),nll_delta=a['nll']-ref['nll'] if a else '',time_overhead_pct=100*(s.secs(a)/s.secs(ref)-1) if a else '',regret_pct=100*(s.secs(a)/s.secs(rows[k,seed,oracle])-1) if feasible and oracle else ''))
writecsv('policy_pairs.csv',pol)
ps2=[]
for k in s.WORK:
 for fraction in s.CAPS:
  for method in ('two_anchor','naive','no_route','fixed_m4','exhaustive'):
   a=[r for r in pol if r['workload']==k and r['fraction']==fraction and r['policy']==method];assert len(a)==2
   ps2.append(dict(workload=k,fraction=fraction,policy=method,mode=a[0]['mode'],success=sum(r['feasible'] for r in a),abstentions=sum(r['mode']=='abstain' for r in a),avoidable_abstentions=sum(r['avoidable_abstention'] for r in a),cap_mib=a[0]['cap_mib'],median_time_overhead_pct=med([r['time_overhead_pct'] for r in a if r['time_overhead_pct']!='']),median_regret_pct=med([r['regret_pct'] for r in a if r['regret_pct']!=''])))
writecsv('policy_summary.csv',ps2)
# Audit state files exactly. Normalized relative L2 and maximum absolute differences against paired full.
if '--from-audit' in sys.argv:
 states=list(csv.DictReader((R/'state_audit.csv').open()))
 for a in states:
  a['seed']=int(a['seed']);r=rows[a['workload'],a['seed'],a['mode']];assert a['sha256']==r['state_sha256']
  for key in ('weights_abs','weights_rel','m1_abs','m1_rel','m2_abs','m2_rel'):a[key]=float(a[key]);assert math.isfinite(a[key]) and a[key]>=0
else:
 import torch as T
 T.set_num_threads(1);states=[]
 for k in s.WORK:
  for seed in (s.DEV,*s.TEST):
   ref=T.load(R/f'state_{k}_{seed}_full.pt',weights_only=True)
   for m in s.MODES:
    p=R/f'state_{k}_{seed}_{m}.pt';r=rows[k,seed,m];sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==r['state_sha256']
    z=T.load(p,weights_only=True);a=dict(workload=k,seed=seed,mode=m,sha256=sha)
    for key in ('weights','m1','m2'):
     x,y=z[key].double(),ref[key].double();assert x.shape==y.shape and x.numel()==r['parameters'] and T.isfinite(x).all();diff=x-y;a[key+'_abs']=float(diff.abs().max());a[key+'_rel']=float(diff.norm()/y.norm().clamp_min(1e-30))
    states.append(a)
 writecsv('state_audit.csv',states)
assert len(states)==63
summary=[]
for k in s.WORK:
 for m in s.MODES:
  a=[r for r in candidates if r['workload']==k and r['mode']==m and r['seed'] in s.TEST]
  summary.append(dict(workload=k,mode=m,n=len(a),peak_mib=med([r['peak_mib'] for r in a]),seconds=med([r['seconds'] for r in a]),rss_reduction_pct=med([r['rss_reduction_pct'] for r in a]),time_reduction_pct=med([r['time_reduction_pct'] for r in a]),max_nll_abs=max(abs(r['nll_delta']) for r in a)))
writecsv('summary.csv',summary)
sel=[r for r in ps2 if r['policy']=='two_anchor'];dev=[r for (k,seed,m),r in rows.items() if seed==s.DEV];anchors=[r for r in dev if r['mode'] in ('m1','full')];wall=[json.loads(l) for l in (R/'wall.jsonl').read_text().splitlines()]
check=dict(rows=len(rows),updates=sum(r['steps'] for r in rows.values()),tokens=sum(r['tokens'] for r in rows.values()),new_chunks=len(storage),historical_chunks=len(hstore),new_storage_exact=sum(r['error']==0 for r in storage),new_storage_max_abs=max(abs(r['error']) for r in storage),new_storage_max_rel=max(r['rel'] for r in storage),historical_storage_exact=sum(r['error']==0 for r in hstore),historical_storage_max_abs=max(abs(r['error']) for r in hstore),historical_storage_max_rel=max(r['rel'] for r in hstore),grad_rel=max(r['grad_rel'] for r in rows.values()),grad_abs=max(r['grad_abs'] for r in rows.values()),loss_abs=max(r['loss_abs'] for r in rows.values()),nll_abs=max(abs(r['nll_delta']) for r in candidates),state_max={key:max(r[key] for r in states) for key in ('weights_rel','weights_abs','m1_rel','m1_abs','m2_rel','m2_abs')},profiles_pass=sum(r['success']==2 and r['median_time_overhead_pct'] is not None and r['median_time_overhead_pct']<=25 and r['median_regret_pct'] is not None and r['median_regret_pct']<=25 for r in sel),selected_success=sum(r['success'] for r in sel),selected_abstentions=sum(r['abstentions'] for r in sel),avoidable_abstentions=sum(r['avoidable_abstentions'] for r in sel),dev_seconds=sum(map(s.secs,dev)),anchor_seconds=sum(map(s.secs,anchors)),dev_wall_seconds=sum(r['seconds'] for r in wall if r['seed']==s.DEV),anchor_wall_seconds=sum(r['seconds'] for r in wall if r['seed']==s.DEV and r['mode'] in ('m1','full')),all_wall_seconds=sum(r['seconds'] for r in wall),anchor_count=len(anchors),dev_count=len(dev),state_count=len(states),environments=list({json.dumps(r['environment'],sort_keys=True) for r in rows.values()}))
check['joint_pass']=check['profiles_pass']==6 and check['new_storage_max_rel']<=.01
assert len(wall)==63
assert all(r['status']==0 for r in wall)
dump('checks.json',check)
print(json.dumps(check,indent=2));print('\nPREDICTION SUMMARY\n'+(R/'prediction_summary.csv').read_text());print('\nPOLICY SUMMARY\n'+(R/'policy_summary.csv').read_text())
