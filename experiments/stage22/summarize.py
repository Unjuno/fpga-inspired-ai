import pathlib,json,statistics as st,csv,math
R=pathlib.Path(__file__).resolve().parent
read=lambda n:json.loads((R/(n+'.json')).read_text())
r=read('training');p=read('pretrain');a=read('audit');m=read('micro');seeds=set(range(2201,2206));modes=('dense','rotate1','postmask1','rotate2','static1','dense165')
assert {(x['seed'],x['mode']) for x in r}=={(s,k) for s in seeds for k in modes} and len(r)==30
assert {x['seed'] for x in p}=={x['seed'] for x in a}=={x['seed'] for x in m}==seeds
assert all(sum(x['block_ns'])==x['ns'] and len(x['block_ns'])==len(x['curve'])==x['steps']//15 and min(x['block_ns'])>0 and all(math.isfinite(y) for y in x['curve']+[x['nll']]) for x in r)
assert all(x['loss_error']==0 and x['max_grad_rel']<1e-5 and x['missing_weight_grad']==4 and x['frozen_state_unchanged'] and x['mask_vs_gate_weight_max']<1e-5 for x in a)
assert all(x['mm_calls']['full']-x['mm_calls']['frozen']==2 and len(x['ns']['full'])==len(x['ns']['frozen'])==20 and x['max_input_grad_abs']<1e-5 for x in m)
b={x['seed']:x for x in r if x['mode']=='dense'};pre={x['seed']:x for x in p};post={x['seed']:x for x in r if x['mode']=='postmask1'};gate={x['seed']:x for x in r if x['mode']=='rotate1'}
assert all(x['nll']==post[s]['nll'] and x['curve']==post[s]['curve'] and x['ff_updates']==post[s]['ff_updates'] for s,x in gate.items())
FWD=248832+196608; FULL=3*FWD; PER_FF=3*96*192; BATCH_TOKENS=256
paired=[]
for x in r:
 s=x['seed'];n=x['steps'];mode=x['mode'];full_mac=FULL*n*BATCH_TOKENS;skip=0 if mode=='postmask1' else PER_FF*(3*n-sum(x['ff_updates']))*BATCH_TOKENS
 assert sum(x['ff_updates'])==n*({'dense':3,'rotate1':1,'postmask1':1,'rotate2':2,'static1':1,'dense165':3}[mode])
 paired.append(dict(seed=s,mode=mode,steps=n,tokens=n*BATCH_TOKENS,ff_updates=sum(x['ff_updates']),train_linear_mac=full_mac-skip,mac_reduction_pct=100*(1-(full_mac-skip)/(FULL*180*BATCH_TOKENS)),sec=x['ns']/1e9,time_reduction_pct=100*(1-x['ns']/b[s]['ns']),total_time_reduction_pct=100*(1-(x['ns']+pre[s]['ns'])/(b[s]['ns']+pre[s]['ns'])),nll=x['nll'],delta_nll=x['nll']-b[s]['nll'],delta_from_pretrain=x['nll']-pre[s]['nll'],time_reduction_vs_postmask_pct=100*(1-x['ns']/post[s]['ns']),delta_vs_dense165=x['nll']-next(z['nll'] for z in r if z['seed']==s and z['mode']=='dense165')))
med=st.median;summary=[]
for mode in modes:
 rs=[x for x in paired if x['mode']==mode];v=[x['time_reduction_pct'] for x in rs];d=[x['delta_nll'] for x in rs];summary.append(dict(mode=mode,n=len(rs),steps=rs[0]['steps'],tokens=rs[0]['tokens'],train_linear_mac=rs[0]['train_linear_mac'],mac_reduction_pct=rs[0]['mac_reduction_pct'],median_sec=med(x['sec'] for x in rs),min_sec=min(x['sec'] for x in rs),max_sec=max(x['sec'] for x in rs),median_time_reduction_pct=med(v),min_time_reduction_pct=min(v),max_time_reduction_pct=max(v),faster=sum(z>0 for z in v),median_total_time_reduction_pct=med(x['total_time_reduction_pct'] for x in rs),median_nll=med(x['nll'] for x in rs),median_delta_nll=med(d),min_delta_nll=min(d),max_delta_nll=max(d),quality_pass=sum(z<=.05 for z in d),median_time_reduction_vs_postmask_pct=med(x['time_reduction_vs_postmask_pct'] for x in rs),median_delta_vs_dense165=med(x['delta_vs_dense165'] for x in rs)))
for name,rows in [('paired',paired),('summary',summary)]:
 with (R/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
mic=[dict(seed=x['seed'],full_ms=med(x['ns']['full'])/1e6,frozen_ms=med(x['ns']['frozen'])/1e6,reduction_pct=100*(1-med(x['ns']['frozen'])/med(x['ns']['full'])),full_mm=x['mm_calls']['full'],frozen_mm=x['mm_calls']['frozen']) for x in m]
with (R/'micro_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(mic[0]),lineterminator='\n');w.writeheader();w.writerows(mic)
print((R/'summary.csv').read_text());print((R/'micro_summary.csv').read_text())
