"""Verify Stage 31 records and reproduce paired summaries. Python stdlib only."""
import csv, hashlib, json, math, pathlib, statistics as st
R=pathlib.Path(__file__).resolve().parent
SEEDS=tuple(range(3101,3106))
MODES=('dense','selective','checkpoint','micro4','micro4_selective')
med=st.median
order=json.loads((R/'order.json').read_text())
assert len(order)==25 and {tuple(p) for p in order}=={(s,k) for s in SEEDS for k in MODES}
records={}
for seed,mode in order:
    assert (R/f'{seed}_{mode}.exit').read_text().strip()=='0'
    x=json.loads((R/f'result_{seed}_{mode}.json').read_text())
    assert (x['seed'],x['mode'])==(seed,mode)
    assert x['steps']==len(x['ns'])==len(x['curve'])==24 and x['tokens']==49152
    assert min(x['ns'])>0 and all(math.isfinite(v) for v in x['curve']+[x['nll']])
    assert x['microbatch']==(4 if mode.startswith('micro4') else 16)
    assert x['route']==('selective' if mode.endswith('selective') else 'checkpoint' if mode=='checkpoint' else 'eager')
    assert len(x['saved_bytes'])==16//x['microbatch'] and min(x['saved_bytes'])>0
    assert 0<=x['grad_rel']<1e-5 and 0<=x['loss_abs']<1e-5
    assert x['before']['VmHWM']>=x['before']['VmRSS']>0
    assert x['after']['VmHWM']>=max(x['after']['VmRSS'],x['before']['VmRSS'])
    assert len(x['environment']['affinity'])==x['environment']['threads']==1
    records[seed,mode]=x
assert len({json.dumps(x['environment'],sort_keys=True) for x in records.values()})==1

def pair(seed,mode,ref):
    x=records[seed,mode];b=records[seed,ref]
    peak=x['after']['VmHWM'];basepeak=b['after']['VmHWM'];inc=peak-x['before']['VmRSS'];baseinc=basepeak-b['before']['VmRSS']
    saved=max(x['saved_bytes']);basesaved=max(b['saved_bytes']);ns=sum(x['ns']);basens=sum(b['ns'])
    return dict(seed=seed,mode=mode,reference=ref,peak_rss_bytes=peak,baseline_rss_bytes=x['before']['VmRSS'],rss_increment_bytes=inc,peak_rss_reduction_pct=100*(1-peak/basepeak),rss_increment_reduction_pct=100*(1-inc/baseinc),saved_bytes=saved,saved_reduction_pct=100*(1-saved/basesaved),seconds=ns/1e9,time_overhead_pct=100*(ns/basens-1),nll=x['nll'],nll_delta=x['nll']-b['nll'],grad_rel=x['grad_rel'],grad_abs=x['grad_abs'],loss_abs=x['loss_abs'])
paired=[pair(seed,mode,'dense') for seed in SEEDS for mode in MODES]+[pair(seed,'micro4_selective','micro4') for seed in SEEDS]
summ=[]
for mode,ref in [(k,'dense') for k in MODES]+[('micro4_selective','micro4')]:
    a=[r for r in paired if r['mode']==mode and r['reference']==ref];assert len(a)==5
    out=dict(mode=mode,reference=ref,n=5,peak_rss_bytes=med(r['peak_rss_bytes'] for r in a),baseline_rss_bytes=med(r['baseline_rss_bytes'] for r in a),rss_increment_bytes=med(r['rss_increment_bytes'] for r in a),saved_bytes=med(r['saved_bytes'] for r in a),seconds=med(r['seconds'] for r in a))
    for key in ('peak_rss_reduction_pct','rss_increment_reduction_pct','saved_reduction_pct','time_overhead_pct','nll_delta'):
        v=[r[key] for r in a];out.update({key:med(v),key+'_min':min(v),key+'_max':max(v)})
    out.update(rss_lower=sum(r['peak_rss_reduction_pct']>0 for r in a),faster=sum(r['time_overhead_pct']<0 for r in a),max_abs_nll_delta=max(abs(r['nll_delta']) for r in a),max_grad_rel=max(r['grad_rel'] for r in a))
    summ.append(out)
primary=next(x for x in summ if x['mode']=='micro4' and x['reference']=='dense')
checks=dict(median_peak_reduction_ge_10=primary['peak_rss_reduction_pct']>=10,all_five_rss_lower=primary['rss_lower']==5,all_abs_nll_delta_le_0005=primary['max_abs_nll_delta']<=.005,median_overhead_le_25=primary['time_overhead_pct']<=25,all_audits_pass=True)
checks['primary_pass']=all(checks.values())
checks.update(runs=len(records),updates=sum(x['steps'] for x in records.values()),training_targets=sum(x['tokens'] for x in records.values()),max_grad_rel=max(x['grad_rel'] for x in records.values()),max_grad_abs=max(x['grad_abs'] for x in records.values()),max_loss_abs=max(x['loss_abs'] for x in records.values()),all_exit_zero=True)
for name,a in [('paired.csv',paired),('summary.csv',summ)]:
    with (R/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n');w.writeheader();w.writerows(a)
(R/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
for x in summ:print(x['mode'],x['reference'],'rss reduction',x['peak_rss_reduction_pct'],'overhead',x['time_overhead_pct'],'NLL max abs',x['max_abs_nll_delta'])
