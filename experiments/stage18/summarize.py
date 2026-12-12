import csv,glob,json,statistics as st,collections as c,pathlib,hashlib
R=pathlib.Path(__file__).resolve().parent
read=lambda p:[r for f in sorted(R.glob(p)) for r in csv.DictReader(f.open())]
def save(n,rows):
 with (R/n).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def quality(pattern,stage):
 rows=read(pattern);out=[];seeds=sorted({int(r['seed']) for r in rows});d={(int(r['seed']),r['mode']):r for r in rows}
 for m in sorted({r['mode'] for r in rows}):
  rs=[d[i,m] for i in seeds];v=[float(r['delta_nll']) for r in rs];o=dict(stage=stage,mode=m,n=len(v),median_delta_nll=st.median(v),min_delta_nll=min(v),max_delta_nll=max(v),median_ppl=st.median(float(r['ppl']) for r in rs),within_005=sum(z<=.05 for z in v))
  if stage=='A':o.update(params=rs[0]['params'],block_mac=rs[0]['block_mac'],cache_bytes_per_token=int(rs[0]['cache_elements'])*4,median_mapping_sec=st.median(float(r['map_s']) for r in rs))
  else:o.update(params=446112,block_mac=248832,cache_bytes_per_token=rs[0]['bytes_per_token'],median_mapping_sec='')
  out.append(o)
 return rows,d,out
a,ad,qa=quality('quality_*.csv','A');b,bd,qb=quality('precision_quality_*.csv','B');save('quality_summary.csv',qa+qb)
paired=[]
for i in range(1801,1806):
 for name,ref in [('obs_refit_12','pca_12'),('alloc_refit','obs_refit_12'),('obs_refit_6','pca_6')]:paired.append(dict(stage='A',seed=i,mode=name,reference=ref,delta_nll=float(ad[i,name]['test_nll'])-float(ad[i,ref]['test_nll'])))
 ref=bd[i,'allocated']['uniform_selected'];paired.append(dict(stage='B',seed=i,mode='allocated',reference=ref,delta_nll=float(bd[i,'allocated']['test_nll'])-float(bd[i,ref]['test_nll'])))
save('paired_summary.csv',paired)
def timing(rows,stage,unit,ref_fn):
 d=c.defaultdict(list);byt={}
 for x in rows:
  k=(int(x[unit]),x['mode'],int(x['B']),int(x['T']));d[k].append(float(x['ms']));byt[k]=int(x['cache_bytes'])
 out=[]
 for B,T in sorted({(int(x['B']),int(x['T'])) for x in rows}):
  for m in sorted({x['mode'] for x in rows}):
   for ref in ref_fn(m):
    ids=sorted(i for i,n,b,t in d if n==m and b==B and t==T);v=[st.median(d[i,m,B,T]) for i in ids];rr=[100*(1-x/st.median(d[i,ref,B,T])) for i,x in zip(ids,v)];out.append(dict(stage=stage,mode=m,reference=ref,B=B,T=T,n=len(ids),reps=len(d[ids[0],m,B,T]),median_ms=st.median(v),min_unit_median_ms=min(v),max_unit_median_ms=max(v),median_reduction_pct=st.median(rr),min_reduction_pct=min(rr),max_reduction_pct=max(rr),cache_bytes=byt[ids[0],m,B,T]))
 return out
at=read('timing_*.csv');bt=read('precision_timing_*.csv');ct=read('stream_timing.csv');save('timing_summary.csv',timing(at,'A','seed',lambda m:['dense_'+m.rsplit('_',1)[1]] if m.endswith('native') else ['dense_group','dense_native'])+timing(bt,'B','seed',lambda m:['dense'])+timing(ct,'C','round',lambda m:['cpp_fp32','torch_'+m.split('_',1)[1]]))
au=read('audit_*.csv');bu=read('precision_audit_*.csv');cu=read('stream_audit.csv');assert (len(a),len(b),len(at),len(bt),len(ct),len(au),len(bu),len(cu))==(45,30,3000,2250,3600,95,30,20)
assert len(read('local_*.csv'))==90 and len(read('precision_local_*.csv'))==30 and len(read('proxy_*.csv'))==105
assert all(int(r['pass_tol'])==1 for r in au+bu) and all(float(r['error'])<1e-4 for r in cu);assert sum(int(r['argmax']) for r in au+bu+cu)==0
assert len(set(p.read_text() for p in R.glob('manifest_*.json')))==1
assert max(abs(float(r['replay_delta'])) for r in b)<1e-5
assert all(int(x['cache_bytes'])==int(x['B'])*(int(x['T'])+1)*int(bd[int(x['seed']),x['mode']]['bytes_per_token']) for x in bt)
checks=dict(quality_rows=len(a)+len(b),timing_repetitions=len(at)+len(bt)+len(ct),candidate_rows=90+30,local_proxy_rows=105,audits=len(au)+len(bu)+len(cu),max_exact_rewrite_logit=max(float(r['logit']) for r in au),max_cache_error=max([float(r['cache']) for r in au]+[float(r['cache_error']) for r in bu]+[float(r['error']) for r in cu]),max_causal_error=max(float(r['causal']) for r in au)+max(float(r['causal_error']) for r in bu),argmax_disagreements=0,baseline_replay_max_nll_delta=max(abs(float(r['replay_delta'])) for r in b),manifest_agreement=True)
(R/'checks_summary.json').write_text(json.dumps(checks,indent=2));print(checks)
