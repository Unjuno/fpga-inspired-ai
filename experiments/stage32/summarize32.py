"""Recompute Stage32 selection checks from frozen plan and raw records."""
import csv,json,pathlib,statistics as st,hashlib,math
R=pathlib.Path(__file__).resolve().parent
DEV=(3201,3202);TEST=(3203,3204,3205);WORK={'w96b16':(96,16),'w96b32':(96,32),'w192b16':(192,16)};CAPS=(.90,.85);GUARD=8*2**20
order=json.loads((R/'order32.json').read_text());rows={}
for part,seeds in [('dev',DEV),('test',TEST)]:
 for k,seed,m in order[part]:
  assert seed in seeds and (k,seed,m) not in rows
  name=f'{k}_{seed}_{m}';assert (R/f'exit_{name}').read_text().strip()=='0';x=json.loads((R/f'run_{name}.json').read_text());assert (x['workload'],x['seed'],x['mode'])==(k,seed,m);d,B=WORK[k]
  assert len(x['ns'])==len(x['curve'])==x['steps']==6 and x['tokens']==6*B*128 and min(x['ns'])>0 and math.isfinite(x['nll']) and x['parameters']==27*d*d+2055*d
  assert x['grad_rel']<1e-5 and x['loss_abs']<1e-5 and x['after']['VmHWM']>=x['before']['VmRSS'] and x['environment']['affinity']==[0] and x['environment']['threads']==1
  x.update(seconds=sum(x['ns'])/1e9,peak=x['after']['VmHWM'],saved=max(x['saved_bytes']));rows[k,seed,m]=x
assert len(rows)==110 and sum(x['steps'] for x in rows.values())==660 and len({json.dumps(x['environment'],sort_keys=True) for x in rows.values()})==1
plans=json.loads((R/'selection32.json').read_text());details=[];profile=[];summ=[]
def write(name,rr):
 with (R/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def med(a):return st.median(a)
for k,(d,B) in WORK.items():
 modes=[f'm{m}' for m in (1,2,4,8,16,32) if m<=B]+['checkpoint','m4s'];ref=f'm{B}';assert all((k,s,m) in rows for s in DEV+TEST for m in modes)
 for part,seeds in [('dev',DEV),('test',TEST)]:
  for m in modes:
   a=[rows[k,s,m] for s in seeds];base=[rows[k,s,ref] for s in seeds];rss=[100*(1-x['peak']/z['peak']) for x,z in zip(a,base)];tm=[100*(x['seconds']/z['seconds']-1) for x,z in zip(a,base)];q=[abs(x['nll']-z['nll']) for x,z in zip(a,base)]
   summ.append(dict(workload=k,split=part,mode=m,n=len(a),median_peak_MiB=med([x['peak']/2**20 for x in a]),median_saved_MiB=med([x['saved']/2**20 for x in a]),median_seconds=med([x['seconds'] for x in a]),rss_reduction_pct=med(rss),rss_reduction_min=min(rss),rss_reduction_max=max(rss),time_overhead_pct=med(tm),time_overhead_min=min(tm),time_overhead_max=max(tm),faster=sum(t<0 for t in tm),max_abs_nll_delta=max(q)))
 for fraction in CAPS:
  cap=int(med([rows[k,s,ref]['peak'] for s in DEV])*fraction)
  f=[m for m in modes if max(rows[k,s,m]['peak'] for s in DEV)+GUARD<=cap and all(abs(rows[k,s,m]['nll']-rows[k,s,ref]['nll'])<=.005 for s in DEV)]
  c=min(f,key=lambda m:(med([sum(rows[k,s,m]['ns']) for s in DEV]),m)) if f else None
  frozen=next(p for p in plans['plans'] if p['workload']==k and p['fraction']==fraction);assert frozen==dict(workload=k,fraction=fraction,cap=cap,choice=c,feasible=f)
  local=[]
  for seed in TEST:
   z=rows[k,seed,ref];x=rows[k,seed,c] if c else None
   o=[rows[k,seed,m] for m in modes if rows[k,seed,m]['peak']<=cap and abs(rows[k,seed,m]['nll']-z['nll'])<=.005];best=min(o,key=lambda x:(x['seconds'],x['mode'])) if o else None
   row=dict(workload=k,fraction=fraction,seed=seed,choice=c,cap_MiB=cap/2**20,peak_MiB=x['peak']/2**20 if x else None,cap_ok=bool(x and x['peak']<=cap),abs_nll_delta=abs(x['nll']-z['nll']) if x else None,rss_reduction_pct=100*(1-x['peak']/z['peak']) if x else None,time_overhead_pct=100*(x['seconds']/z['seconds']-1) if x else None,oracle=best['mode'] if best else None,regret_pct=100*(x['seconds']/best['seconds']-1) if x and best else None,choice_seconds=x['seconds'] if x else None,baseline_seconds=z['seconds'],oracle_seconds=best['seconds'] if best else None);local.append(row);details.append(row)
  if c:
   rr=med([x['rss_reduction_pct'] for x in local]);over=med([x['time_overhead_pct'] for x in local]);reg=med([x['regret_pct'] for x in local]);ok=sum(x['cap_ok'] and x['abs_nll_delta']<=.005 for x in local);speedups=sum(x['time_overhead_pct']<0 for x in local);dev_s=sum(x['seconds'] for (w,s,m),x in rows.items() if w==k and s in DEV);savings=[x['baseline_seconds']-x['choice_seconds'] for x in local];amort=med(savings);break_even=math.ceil(dev_s/amort) if amort>0 else None
   profile.append(dict(workload=k,fraction=fraction,choice=c,cap_MiB=cap/2**20,median_peak_MiB=med([x['peak_MiB'] for x in local]),rss_reduction_pct=rr,time_overhead_pct=over,time_overhead_min=min(x['time_overhead_pct'] for x in local),time_overhead_max=max(x['time_overhead_pct'] for x in local),median_regret_pct=reg,max_regret_pct=max(x['regret_pct'] for x in local),max_abs_nll_delta=max(x['abs_nll_delta'] for x in local),feasible_count=ok,faster=speedups,offline_dev_train_s=dev_s,hypothetical_break_even_train_only_runs=break_even,pass_profile=ok==3 and over<=25 and reg<=15))
  else:raise RuntimeError('No feasible mode: coverage fails')
write('candidate_summary.csv',summ);write('heldout_pairs.csv',details);write('policy_summary.csv',profile)
checks=dict(runs=len(rows),dev_runs=sum(s in DEV for k,s,m in rows),heldout_runs=sum(s in TEST for k,s,m in rows),updates=sum(x['steps'] for x in rows.values()),train_targets=sum(x['tokens'] for x in rows.values()),max_grad_rel=max(x['grad_rel'] for x in rows.values()),max_grad_abs=max(x['grad_abs'] for x in rows.values()),max_loss_abs=max(x['loss_abs'] for x in rows.values()),max_abs_test_nll_delta=max(x['max_abs_nll_delta'] for x in summ),dev_training_s=sum(x['seconds'] for (k,s,m),x in rows.items() if s in DEV),heldout_training_s=sum(x['seconds'] for (k,s,m),x in rows.items() if s in TEST),dev_wall_parts_s=sum(int(i) for i in (R/'dev_wall_parts_ns.txt').read_text().splitlines())/1e9,heldout_wall_parts_s=sum(int(i) for i in (R/'test_wall_parts_ns.txt').read_text().splitlines())/1e9,selection_ms=plans['selection_ns']/1e6,manifest_equal_stage31=json.loads((R/'manifest32.json').read_text())==json.loads((R/'manifest.json').read_text()),profile_pass=sum(x['pass_profile'] for x in profile),primary_pass=all(x['pass_profile'] for x in profile if x['workload']=='w96b32'),environment=next(iter(rows.values()))['environment'])
(R/'checks32.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks,indent=2));print((R/'policy_summary.csv').read_text())
